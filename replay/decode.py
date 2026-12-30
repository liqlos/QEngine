import ctypes as C
import json
import os
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from engine import Engine

PROMPTS = [
    "Write a Python streaming parser for a file of JSON lines, log malformed lines and include three realistic unit tests.",
    "You have a weather(city,day) tool. Generate one JSON call per day and city to check London, Warsaw and Tokyo each day next week. Output a JSON list.",
    "Докажи двумя способами, что сумма первых n нечётных чисел равна n в квадрате. Покажи примеры.",
    "Implement a bounded LRU cache in C++17. Explain iterator invalidation and use O(1) operations.",
    "Plan an investigation of a slow PostgreSQL query on a 50 million row sales table. Provide SQL examples.",
    "Create a small TypeScript library for retrying failed HTTP calls using an AbortSignal. Provide example usage.",
    "Provide a QA test matrix for a cart with taxes and multiple currencies in Markdown.",
    "Explain a warp-level prefix scan in CUDA and implement it in a single kernel.",
]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def counters(engine):
    rows = np.zeros((4, 9, 3), dtype=np.uint64)
    require(engine.lib.sm86_stats(C.c_void_p(rows.ctypes.data)) == 0, "sm86_stats")
    return rows


def decode(engine, slots, steps, tokens):
    for _ in range(steps):
        chunks = engine.step_batch(slots)
        require(len(chunks) == len(slots) and all(len(row) == 1 for row in chunks), "expected one token per slot")
        tokens.append([row[0] for row in chunks])


def main():
    mode = int(os.environ["SM86_DOWN"])
    batches = [int(b) for b in os.environ.get("BATCHES", "6").split(",")]
    steps, warm = int(os.environ.get("STEPS", 128)), int(os.environ.get("WARM", 16))
    require(steps > 0 and warm >= 1 and batches == sorted(set(batches)) and 1 <= batches[0] <= batches[-1] <= 8,
            "use strictly increasing batch sizes in 1..8 and positive steps/warmup")
    require(steps * len(batches) + warm * len(batches) < 3968, "too many tokens for the slot")
    model = os.environ["MODEL"]
    tokenizer = Tokenizer.from_file(model + "/tokenizer.json")
    engine = Engine(model, devices="0", max_t=4096)
    rt = C.CDLL("libcudart.so.13")
    drv = C.CDLL("libcuda.so.1")
    slots, tokens, records = [], [], []
    profiling = os.environ.get("PROFILE", "")
    try:
        for b in batches:
            for i in range(len(slots), b):
                engine.set_sampling(0.0, seed=10 + i)
                ids = tokenizer.encode("<|im_start|>user\n" + PROMPTS[i] + "<|im_end|>\n<|im_start|>assistant\n").ids
                first, _, slot = engine.start(ids, k=0, affinity=i + 1)
                require(slot not in slots, "slot reused")
                engine.set_no_lookup(slot)
                slots.append(slot)
                tokens.append([first])
            decode(engine, slots, warm, tokens)
            require(rt.cudaDeviceSynchronize() == 0, "warmup failed")
            if mode == -1:
                before = counters(engine)
            if profiling:
                require(drv.cuProfilerStart() == 0, "cuProfilerStart")
            start = time.perf_counter_ns()
            decode(engine, slots, steps, tokens)
            require(rt.cudaDeviceSynchronize() == 0, "decode failed")
            ns = time.perf_counter_ns() - start
            if profiling:
                require(drv.cuProfilerStop() == 0, "cuProfilerStop")
            record = dict(arm=mode, batch=b, warm=warm, steps=steps)
            if mode == -1:
                delta = counters(engine) - before
                record.update(launches=delta[:, b, 0].tolist(), words_each=steps * 40 * b * 2048,
                              mismatches=int(delta[:, :, 1].sum()), nonfinite=int(delta[:, :, 2].sum()))
                print("CHECK", json.dumps(record), flush=True)
                require(np.all(delta[:, b, 0] == steps * 40) and delta[:, :, 0].sum() == steps * 40 * len(delta),
                        "missing or unexpected layer launches")
                require(not np.any(delta[:, :, 1:]), "bit mismatch or non-finite output")
            elif not profiling:
                record.update(ms_step=round(ns / steps / 1e6, 5), tokens_s=round(steps * b * 1e9 / ns, 3))
            records.append(record)
        if mode == -1:
            require(not np.any(counters(engine)[:, :, 1:]), "bit mismatch outside timed region")
    finally:
        for slot in slots:
            engine.release(slot)
        engine.close()
    ref = Path("reference.json")
    if ref.exists():
        expected = json.loads(ref.read_text())
        require(tokens == expected, f"token stream differs from reference for arm {mode}")
        status = "equal"
    else:
        require(mode in (0, -1), "start with the stock kernel")
        ref.write_text(json.dumps(tokens))
        status = "reference"
    print("DECODE", json.dumps(dict(results=records, token_count=sum(map(len, tokens)), tokens=status)), flush=True)


if __name__ == "__main__":
    main()
