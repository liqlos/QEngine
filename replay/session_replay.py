"""Replay local token windows on one GPU. Never execute sampled calls or print conversation tokens."""
import argparse
from contextlib import nullcontext
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct
from time import perf_counter_ns

import numpy as np

from decode import Engine, require
from p0_direct import make_optional_readers, qwen4_default_k
from sweep import config


def measure(engine, prompt, cap, stops, fixed, scores, profile, progress=None, head=None, draft_k=0):
    engine.set_sampling(0.0, seed=13)
    if profile:
        driver = C.CDLL("libcuda.so.1")
    if draft_k:
        require(not (scores or profile or head), "row checks and profiler ranges require K=0")
        read_drafts = make_optional_readers(engine)["draft_stats"]
        require(read_drafts is not None, "need native draft statistics")
    delays, output = [], []
    score_bytes = bytearray()
    if profile in ("prefill", "both"):
        require(driver.cuProfilerStart() == 0, "prefill profile")
    start = perf_counter_ns()
    first, cached, slot = engine.start(prompt, k=draft_k, affinity=1001)
    tt = perf_counter_ns()
    try:
        if profile == "prefill":
            require(driver.cuProfilerStop() == 0, "prefill stop")
        if draft_k:
            engine.set_limit(slot, cap - 1)
            engine.resume(slot)
            initial = read_drafts(slot)
        else:
            engine.set_no_lookup(slot)
        if fixed:
            engine.set_ignore_eos(slot, True)
        if scores:
            engine.mask_buffer(slot).fill(0xFFFFFFFF)
            engine.constrain(slot)
            engine.capture_logits(slot)
            require(engine.logits_batched(slot), "need batched logits")
        require(first >= 0 and slot >= 0, "initial token")
        output.append(first)
        if head:
            head(0)
        if progress:
            progress(output, cached)
        while len(output) < cap and (fixed or output[-1] not in stops):
            if profile == "decode" and len(output) == 17:
                require(driver.cuProfilerStart() == 0, "decode start")
            before = perf_counter_ns()
            # The server uses the scalar step for one unconstrained conversation.
            rows = [engine.step()] if draft_k else engine.step_batch([slot])
            delays.append((perf_counter_ns() - before) / 1e6)
            if draft_k:
                require(0 < len(rows[0]) <= cap - len(output), "invalid step length")
                for i, tok in enumerate(rows[0]):
                    output.append(tok)
                    if not fixed and tok in stops:
                        if i + 1 < len(rows[0]):
                            require(engine.trim(slot, len(prompt) + len(output) - 1), "cannot trim past EOS")
                        break
            else:
                require(len(rows) == 1 and len(rows[0]) == 1, "expected one greedy token")
                output.append(rows[0][0])
            if head:
                head(len(output) - 1)
            if progress and len(output) % 12 == 0:
                progress(output, cached)
            if scores:
                top, val, lse = engine.logits_top(slot, 0)
                require(len(top) == len(val) == 64, "missing candidates")
                score_bytes.extend(top.tobytes() + val.tobytes() + struct.pack("<d", lse))
            if profile in ("decode", "both") and (len(output) == 113 or
                    (17 < len(output) < 113 and (len(output) == cap or not fixed and output[-1] in stops))):
                require(driver.cuProfilerStop() == 0, "decode stop")
        end = perf_counter_ns()
        if draft_k:
            delta = [end_value - start_value for end_value, start_value in zip(read_drafts(slot), initial)]
    finally:
        engine.release(slot)
    if draft_k:
        engine.add_corpus(output[:-1] if output[-1] in stops else output)
    done = perf_counter_ns()
    timing = dict(ttft_ms=(tt - start) / 1e6, decode_ms=(end - tt) / 1e6, total_ms=(done - start) / 1e6,
                  step_ms=np.percentile(delays, [50, 95, 99]).tolist() if delays else [])
    if os.getenv("SM86_SAMPLE"):
        timing["start_ns"] = start
    if draft_k:
        timing.update(draft_k=draft_k, step_calls=len(delays), draft_steps=delta[0],
                      model_proposed=delta[1], model_accepted=delta[2],
                      lookup_proposed=delta[3], lookup_accepted=delta[4])
    return output, cached, score_bytes, timing


def head_reader(engine, file, saving, rows, screen):
    read = engine.lib.sm86_last_row
    read.argtypes = [C.c_void_p] * 4
    mapping = np.empty(engine.vocab(), dtype=np.int32)
    logits = np.empty(engine.vocab(), dtype=np.float32)
    residual = np.empty(8192, dtype=np.float32)
    if screen:
        collect = engine.lib.sm86_h4_screen
        collect.argtypes = [C.c_void_p] * 3
        ids = np.empty(16, dtype=np.int32)
        coarse = np.empty(16, dtype=np.float32)

    def check(row):
        if row >= rows:
            return
        size = read(engine.h, None if row else mapping.ctypes.data, logits.ctypes.data,
                    residual.ctypes.data if row else None)
        require(size == len(residual), "expected TP1 Q35")
        if row == 0:
            require(np.array_equal(np.sort(mapping), np.arange(len(mapping))), "invalid vocabulary permutation")
        require(np.isfinite(logits).all() and np.ptp(logits) > 0, "invalid logits")
        if row:
            require(np.isfinite(residual).all() and np.ptp(residual) > 0, "invalid residual")
        for name, data in (("logits", logits), ("residual", residual) if row else ("vocabulary", mapping)):
            if saving:
                file.write(data)
            else:
                ref = file.read(data.nbytes)
                require(len(ref) == data.nbytes, "truncated head reference")
                diff = np.count_nonzero(data.view(np.uint32) != np.frombuffer(ref, np.uint32))
                require(not diff, f"{name} row {row} differs in {diff} words")
        if screen:
            count = collect(engine.h, ids.ctypes.data, coarse.ctypes.data)
            require(16 <= count <= len(logits) and 0 <= ids.min() and ids.max() < len(logits)
                    and len(np.unique(ids)) == 16 and np.isfinite(coarse).all(), "invalid H4 screen")
            screen.write(struct.pack("<i", count))
            screen.write(ids)
            screen.write(coarse)
    return check


def vocab_reader(engine, file, saving):
    read = engine.lib.qe_debug_logits
    read.argtypes = [C.c_void_p, C.c_void_p]
    read.restype = C.c_int
    logits = np.empty(engine.vocab(), dtype=np.float32)

    def check(row):
        require(read(engine.h, logits.ctypes.data) == len(logits), "incomplete vocabulary")
        require(np.isfinite(logits).all() and np.ptp(logits) > 0, "invalid vocabulary row")
        digest = hashlib.sha256(logits).digest()
        if saving:
            file.write(digest)
        else:
            require(file.read(len(digest)) == digest, f"vocabulary mismatch row {row}")
    return check


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--arm", default="native")
    p.add_argument("--arms", nargs="+", help="Replay lab profiles in order in one process, with separate CUDA graph keys")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--record", type=Path)
    g.add_argument("--check", type=Path)
    p.add_argument("--turns", type=int)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--pair", action="store_true", help="stock, candidate, candidate, stock within the same load")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--default-drafts", action="store_true",
                   help="Use the Qwen4 server's draft count, lookup policy and single-slot step")
    p.add_argument("--scores", action="store_true")
    p.add_argument("--screen", type=Path, help="private H4 count, local IDs and coarse scores alongside --head")
    p.add_argument("--head", type=int, default=0, metavar="ROWS", help="audit full greedy rows per turn with AUDIT_HEAD=1")
    p.add_argument("--vocab-digest", type=Path,
                   help="private prefix for every qe_debug_logits row, native writes and other arms verify")
    p.add_argument("--verify-vocab", action="store_true",
                   help="check an existing --vocab-digest with a native library instead of recording it")
    p.add_argument("--profile", choices=("decode", "prefill", "both"))
    p.add_argument("--profile-turn", type=int, default=0)
    args = p.parse_args()
    os.umask(0o077)
    data = json.loads(args.trace.read_bytes())
    pool = data["pool"]
    turns = args.turns or len(data["caps"])
    require(0 < turns <= len(data["caps"]) and args.blocks > 0, "invalid request")
    require(not args.record or args.arm == "native", "record with native engine")
    if args.screen:
        require(args.head and args.check and not args.pair and args.blocks == 1, "screen needs a single --head comparison")
    if args.head:
        require(args.head > 0 and (args.record or args.check) and not args.scores and not args.profile,
                "head inspection needs a private reference and ordinary greedy decoding")
    if args.verify_vocab:
        require(args.vocab_digest and args.check, "--verify-vocab needs --vocab-digest and --check")
    if args.vocab_digest:
        require((args.record or args.check) and not (args.head or args.scores or args.profile or args.pair)
                and args.blocks == 1, "single pass with token reference required")
    if args.pair:
        require(args.arm not in ("native", "stock") and args.check and args.blocks == 1, "pair needs a candidate and reference")
    if args.arms:
        require(args.check and args.arm == "native" and args.blocks == 1 and not args.pair and not args.vocab_digest,
                "profile sweep requires a single reference check")
        require("native" not in args.arms, "use stock for the unmodified path inside the lab library")
    history = data.get("history")
    if history is None:
        require(len(data["initial"]) + sum(map(len, data["inc"])) + sum(data["caps"]) +
                len(data["separator"]) * turns < pool, "trace exceeds KV pool")
    else:
        require(len(history) + 1 == len(data["caps"]), "missing recorded turns")
    require(int(os.environ.setdefault("FLASH_KV_POOL_TOKENS", str(pool))) >= pool, "KV pool too small")
    model = os.environ["MODEL"]
    if args.default_drafts:
        require(args.blocks == 1, "use a fresh process to reset the lookup corpus")
        require(args.arm == "native" and not (args.pair or args.arms or args.scores or args.profile or
                                              args.head or args.vocab_digest), "default drafts require a native token replay")
    draft_k = qwen4_default_k(model) if args.default_drafts else 0
    eos = json.loads((Path(model) / "generation_config.json").read_bytes())["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos])
    gold = json.loads(args.check.read_bytes()) if args.check else None
    if gold:
        require(len(gold) >= turns, "incomplete reference")
    engine = Engine(model, devices="0", max_t=pool)
    try:
        require(engine.max_t >= pool, "shorter actual max context")
        arms = args.arms or (("stock", args.arm, args.arm, "stock") if args.pair else [args.arm] * args.blocks)
        # Distinct profiles must not reuse the first profile's captured kernels.
        graph_ids = {}
        for block, arm in enumerate(arms):
            engine.reset()
            if arm != "native":
                graph_id = graph_ids.setdefault(arm, len(graph_ids) + 1) if args.arms else 1
                require(engine.lib.sm86_arm(config(arm, graph_id, 0)) == 0, "selector")
            ids = list(data["initial"])
            recorded, previous = [], 0
            for turn, cap in enumerate(data["caps"][:turns]):
                require(len(ids) + cap < pool, "turn exceeds KV pool")
                key = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
                if gold:
                    require(gold[turn]["key"] == key and gold[turn]["fixed"] == args.fixed, f"turn {turn} different input")
                    require(gold[turn].get("draft_k", 0) == draft_k, f"turn {turn} different draft mode")
                saving = args.record and not block
                headfile = Path(f"{args.check or args.record}.{turn}.head") if args.head else None
                if args.vocab_digest:
                    headfile = Path(f"{args.vocab_digest}.{turn}.sha256")
                    saving = arm == "native" and not args.verify_vocab
                dump = Path(f"{args.screen}.{turn}.screen") if args.screen else None
                with (headfile.open("xb" if saving else "rb") if headfile else nullcontext()) as file, \
                        (dump.open("xb") if dump else nullcontext()) as screen:
                    head = vocab_reader(engine, file, saving) if args.vocab_digest else (
                        head_reader(engine, file, saving, args.head, screen) if file else None)
                    output, cached, raw, timing = measure(engine, ids, cap, stops, args.fixed, args.scores,
                                                          args.profile if turn == args.profile_turn else None, head=head,
                                                          draft_k=draft_k)
                    if file and not saving:
                        require(not file.read(1), "unread head reference")
                if args.vocab_digest:
                    timing.update(vocab_rows=len(output), vocabulary=engine.vocab(), vocab_verified=not saving)
                if args.head:
                    timing.update(head_rows=min(len(output), args.head), vocabulary=engine.vocab())
                require(0 <= cached <= len(ids) and (cached == 0 if not turn else history is not None or cached >= previous * .9),
                        f"cache turn {turn} previous={previous} hit={cached}")
                row = dict(key=key, cached=cached, fixed=args.fixed, output=output)
                if draft_k:
                    row.update(draft_k=draft_k, counts=[timing[key] for key in (
                        "step_calls", "draft_steps", "model_proposed", "model_accepted", "lookup_proposed", "lookup_accepted")])
                if gold:
                    ref = gold[turn]
                    require(ref["cached"] == cached, f"turn {turn} different cache hit")
                    if output != ref["output"]:
                        n = min(len(output), len(ref["output"]))
                        at = next((i for i in range(n) if output[i] != ref["output"][i]), n)
                        raise ValueError(f"greedy mismatch turn={turn} at={at}")
                    if draft_k:
                        require(ref["counts"] == row["counts"], f"turn {turn} different draft counts")
                if raw:
                    refpath = args.check or args.record
                    if refpath:
                        f = Path(str(refpath) + f".{turn}.logits")
                        if args.record and not block:
                            with f.open("xb") as out:
                                out.write(raw)
                        else:
                            require(f.read_bytes() == raw, f"logits mismatch turn={turn}")
                if "ptest1" in arm:
                    words = (C.c_ulonglong * 16)()
                    require(engine.lib.sm86_pp_counts(words) == 0, "prefill counters")
                    require(not any(words[8:]), f"prefill mismatch at turn {turn} {words[8:]}")
                    if not turn:
                        require(all(words[:7]), "prefill checks incomplete")
                        if any(t.startswith("pidx") and int(t[4:]) >= 10 for t in arm.split("+")):
                            require(words[7] > 0, "no score comparisons")
                    timing["compared_u32_cumulative"] = words[:8]
                recorded.append(row)
                summary = dict(case=args.trace.stem, block=block, turn=turn, pool=pool, arm=arm,
                               gpu=os.getenv("CUDA_VISIBLE_DEVICES"), library=Path(os.environ["QE_LIB"]).name,
                               profile=args.profile, graph_mb=os.getenv("FLASH_GRAPH_MB"),
                               archive_gb=os.getenv("FLASH_KV_ARCHIVE_GB"), plain=os.getenv("FLASH_SM86_PLAIN"),
                               idx_rows=os.getenv("FLASH_SM86_IDX_ROWS"), lend=os.getenv("FLASH_SM86_LEND"),
                               reuse=os.getenv("FLASH_SM86_REUSE"), big=os.getenv("FLASH_PFB_BIG"),
                               touch=os.getenv("FLASH_SM86_TOUCH"), waves=os.getenv("FLASH_SM86_WAVES"),
                               w8=os.getenv("FLASH_SM86_W8"), stage_mb=os.getenv("FLASH_PF_STAGE_MB"),
                               chunks=os.getenv("FLASH_SM86_ARCHIVE_CHUNKS"),
                               fixed=args.fixed, scores=len(raw) // 520, checked=bool(gold), prompt=len(ids), cached=cached,
                               new=len(ids)-cached, cap=cap, output=len(output), stop=output[-1] in stops, **timing)
                print("SESSION", json.dumps(summary), flush=True)
                previous = len(ids) + len(output) - 1
                if turn + 1 < turns:
                    if history is None:
                        ids.extend(output[:-1] if output[-1] in stops else output)
                        ids.extend(data["separator"])
                    else:
                        added = len(data["inc"][turn - 1]) if turn else data["opening_addition"]
                        del ids[len(ids) - added:]
                        ids.extend(history[turn])
                    ids.extend(data["inc"][turn])
            if args.record and not block:
                with args.record.open("x") as f:
                    json.dump(recorded, f)
                gold = recorded
    finally:
        engine.close()


if __name__ == "__main__":
    main()
