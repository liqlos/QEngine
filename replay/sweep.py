import ctypes as C
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from decode import Engine, PROMPTS, decode, require

MODES = dict(inp=8, out=28, hd=184, hu=24, mid=14, rt=30, rec=23, gu=24, dn=32, pf=8191, side=255, att=5, sh=9, layout=5, idx=29, scr=6, rows=6, pgu=34, ptest=1, patt=66, phd=2, pdn=2, pjobs=6, pidx=14, ix=17, ab=8, phu=10, ce=6)


def config(label, index, audit):
    values = dict.fromkeys(MODES, 0)
    if label != "stock":
        for term in label.split("+"):
            match = re.fullmatch(r"([a-z]+)([0-9]+)", term)
            require(match is not None, term)
            key, value = match[1], int(match[2])
            require(key in MODES and not values[key] and 0 < value <= MODES[key], term)
            require(key != "idx" or value not in (6, 7, 8), "reserved for prefill")
            require(not (key == "rt" and value == 3), term)
            require(key != "hd" or value <= 46 or 81 <= value <= 98 or 110 <= value <= 129 or value in (165, 184), term)
            require(key != "pgu" or value <= 9 or value in (27, 34), term)
            require(key != "patt" or value <= 8 or value in (34, 35, 39, 49, 53, 59, 66), term)
            values[key] = value
    require(values["inp"] != 8 or values["hu"], "inp8 requires hu1 or hu2")
    require(values["rec"] != 11 or (values["out"] >= 18 and values["side"] < 8), "rec11 needs Z ready")
    require(values["side"] < 8 or values["inp"] == 8, "GDN split requires packed input")
    require(values["hu"] < 3 or values["hd"] in (3, 4, 5, 6) or values["hd"] >= 11, "need packed mix")
    require(values["rt"] < 10 or values["hu"], "router needs HCU pack")
    require(not values["mid"] or values["hd"] >= 11, "custom mix requires concurrent HC")
    require((not 21 <= values["dn"] <= 24 and values["out"] < 27) or 11 <= values["hd"] <= 20,
            "fused R update requires shadow HC")
    require((values["gu"] < 17 and values["dn"] < 25) or values["rt"] >= 10, "single rank routing")
    require(not values["sh"] or values["gu"] >= 7, "shared gate needs overlap")
    require(not values["layout"] or values["dn"] in (15, 17) and values["gu"] in (7, 8, 14, 15),
            "compact activations for dn15 or dn17")
    require(not values["ce"] or (values["side"] & 1 and values["side"] & 24 and values["rec"] == 8),
            "early history requires split GDN with rec8")
    if not audit and label == "stock":
        index = 0
    fields = list(values.values())
    fields.insert(list(values).index("rows"), audit)
    return (C.c_int * (len(fields) + 1))(index, *fields)


def recording(lib):
    n = lib.sm86_trace(None)
    require(n > 0, "no tensors captured")
    data = np.empty(n, dtype=np.uint8)
    require(lib.sm86_trace(C.c_void_p(data.ctypes.data)) == n, "incomplete capture")
    return data


def layout(lib, audit):
    fields = []
    end = C.c_size_t()
    while label := lib.sm86_field(len(fields), C.byref(end)):
        fields.append((label.decode(), end.value))
    counts = Counter(label for label, _ in fields)
    if audit == 3:
        require(counts == Counter(split=80, qsa=10), "missing attention layers")
        return fields
    for name, n in dict(w8=80, hcd=81, R=81, hh=81, rinv=81, inj=80, x=81, xh=81,
                        logits=40, selected=40, coeff=40, shared=40, count=40, counter=40,
                        jobs=40, gu=40, down=40, rec=30, ab=30, cv=30, out=30,
                        idx=10, q=10, nsel=10, qsa=10, scores=10 if audit == 2 else 0,
                        keylist=10 if audit == 2 else 0, state=30 if audit == 2 else 0).items():
        require(counts[name] == n, f"{name}: expected {n}, got {counts[name]}")
    return fields


def check_record(gold, actual, fields, label, batch, step):
    require(actual.shape == gold.shape, "different capture lengths")
    if np.array_equal(gold, actual):
        return
    pos = int(np.argmax(gold != actual))
    begin = 0
    ids = Counter()
    for field, end in fields:
        if pos < end:
            raise RuntimeError(f"{label} b{batch} step {step} {field}[{ids[field]}] byte {pos - begin} "
                               f"expected 0x{gold[pos]:02x}, got 0x{actual[pos]:02x}")
        ids[field] += 1
        begin = end
    raise RuntimeError("unknown tensor")


def prompts(tokenizer, size):
    def encode(text):
        return tokenizer.encode(text).ids

    if not size:
        return [encode("<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n") for p in PROMPTS]
    prefix = encode("<|im_start|>user\nReview this CUDA source. Point out memory bottlenecks and give examples.\n")
    suffix = encode("<|im_end|>\n<|im_start|>assistant\n")
    body = (Path(__file__).resolve().parents[1] / "build/engine/src/flash/flash_kernels.cuh").read_text()
    if size > 32768:
        body += (Path(__file__).resolve().parents[1] / "build/engine/src/flash/flash.cu").read_text()
    n = size - len(prefix) - len(suffix)
    require(n > 0 and size <= 98304, "invalid prompt size")
    cases = []
    for i in range(len(PROMPTS)):
        j = i * 32768
        code = encode(body[j:j + size * 7])[:n]
        require(len(code) == n, "prompt too short")
        cases.append(prefix + code + suffix)
    return cases


def main():
    labels = sys.argv[1:]
    require(labels and labels[0] == "stock" and len(labels) == len(set(labels)), "start with stock, one entry per arm")
    warm = int(os.environ.get("WARM", 20))
    audit = int(os.environ.get("AUDIT", 0))
    if audit:
        # sm86_arm allocates a 384 MiB tensor trace after the weight budget is fixed.
        os.environ.setdefault("FLASH_EC_MARGIN_MB", "640")
    steps = int(os.environ.get("STEPS", 2 if audit else 128))
    blocks = int(os.environ.get("BLOCKS", 1))
    batches = list(map(int, os.environ.get("BATCHES", "6").split(",")))
    require(steps > 0 and warm >= 3 and blocks > 0, "invalid step counts")
    require(all(1 <= b <= 8 for b in batches) and audit in (0, 1, 2, 3), "invalid batch or audit")
    configs = {name: config(name, i + 1, audit) for i, name in enumerate(labels)}
    model = os.environ["MODEL"]
    tokenizer = Tokenizer.from_file(model + "/tokenizer.json")
    context = int(os.environ.get("CONTEXT", 0))
    session = os.environ.get("SESSION_TRACE")
    if session:
        prefix = json.loads(Path(session).read_bytes())["initial"]
        context = context or len(prefix)
        require(0 < context <= len(prefix) and batches == [1], "invalid session slice")
        ids = [prefix[:context]]
    else:
        ids = prompts(tokenizer, context)
    limit = max(4096, ((max(map(len, ids)) + warm + steps + 512) // 512) * 512)
    require(limit * max(batches) <= int(os.environ["FLASH_KV_POOL_TOKENS"]), "insufficient KV pool")
    rng = random.Random(3090)
    engine = Engine(model, devices="0", max_t=limit)
    lib = engine.lib
    lib.sm86_trace.restype = C.c_size_t
    lib.sm86_field.restype = C.c_char_p
    rt = C.CDLL("libcudart.so.13")
    drv = C.CDLL("libcuda.so.1")
    target = os.environ.get("PROFILE_TARGET")
    if target:
        require(target in labels and not audit and blocks == 1 and len(batches) == 1, "profile one arm")
    preheat = not target and not audit
    slots = []
    try:
        for b in batches:
            reference, saved, fields = None, [], None
            for block in range(-int(preheat), blocks):
                order = labels.copy() if block >= 0 else ["stock"]
                rng.shuffle(order)
                if reference is None:
                    order.remove("stock")
                    order.insert(0, "stock")
                for name in order:
                    require(lib.sm86_arm(configs[name]) == 0, "sm86_arm")
                    tokens = []
                    for i in range(b):
                        engine.set_sampling(0.0, seed=10 + i)
                        first, _, slot = engine.start(ids[i], k=0, affinity=i + 1)
                        require(slot not in slots, "slot reused")
                        engine.set_no_lookup(slot)
                        slots.append(slot)
                        tokens.append([first])
                    decode(engine, slots, warm, tokens)
                    require(rt.cudaDeviceSynchronize() == 0, "warmup failed")
                    result = dict(arm=name, batch=b, block=block, steps=steps, warm=warm, context=context)
                    if audit:
                        current = layout(lib, audit)
                        require(steps * current[-1][1] <= 8 * 1024**3, "audit >8 GiB, reduce STEPS")
                        if fields is None:
                            fields = current
                        require(fields == current, "different field layout")
                        for step in range(steps):
                            decode(engine, slots, 1, tokens)
                            data = recording(lib)
                            if reference is None:
                                saved.append(data)
                            else:
                                check_record(saved[step], data, fields, name, b, step)
                        result.update(audit=audit, nbytes=sum(d.size for d in saved), tensors=len(fields) * steps)
                    else:
                        if target == name:
                            require(drv.cuProfilerStart() == 0, "profiler start")
                        if "rt22" in name:
                            lib.sm86_rt_probe(None)
                        t = time.perf_counter_ns()
                        decode(engine, slots, steps, tokens)
                        require(rt.cudaDeviceSynchronize() == 0, "decode failed")
                        dt = time.perf_counter_ns() - t
                        if target == name:
                            require(drv.cuProfilerStop() == 0, "profiler stop")
                        if "rt22" in name:
                            a = np.empty((4096, 10), dtype=np.uint32)
                            n = lib.sm86_rt_probe(C.c_void_p(a.ctypes.data))
                            require(n == min(4096, steps * 40), "wrong number of router samples")
                            np.savetxt(Path(__file__).resolve().parents[1] / f"build/rt-clock-{b}.csv", a[:n], delimiter=",", fmt="%d")
                        if not target:
                            result.update(ms_step=round(dt / steps / 1e6, 5), tokens_s=round(b * steps * 1e9 / dt, 3))
                    if reference is None:
                        reference = tokens
                        result["tokens"] = "reference"
                    else:
                        if tokens != reference:
                            k = next(i for i in range(len(tokens)) if tokens[i] != reference[i])
                            raise RuntimeError(f"{name} b{b} token mismatch at offset {k}, "
                                               f"expected {reference[k]}, got {tokens[k]}")
                        result["tokens"] = "equal"
                    print("PREHEAT" if block < 0 else "SM86", json.dumps(result), flush=True)
                    for slot in slots:
                        engine.release(slot)
                    slots.clear()
    finally:
        for slot in slots:
            engine.release(slot)
        engine.close()
        require(lib.sm86_free() == 0, "sm86_free")


if __name__ == "__main__":
    main()
