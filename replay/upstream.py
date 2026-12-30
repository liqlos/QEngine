"""Run one clean QEngine library per process on the shareable coding fixture.

Set MODEL, QE_LIB and PYTHONPATH=<upstream>/server. Use a fresh output path.
Compare summaries only within a series using the same case order and settings.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

from p0_direct import make_optional_readers, maybe_sync_device, qwen4_default_k, read_stops, run_trial
from p0_fixture import load_fixture, sha256_ids


def thread_wait_ns():
    """Time the calling thread spent runnable but waiting for a CPU on Linux."""
    try:
        return int(Path("/proc/thread-self/schedstat").read_text().split()[1])
    except OSError:
        return None


def wait_for_cpu():
    """Sample Linux CPU pressure before admission, never during inference."""
    def pressure_us():
        return int(Path("/proc/pressure/cpu").read_text().splitlines()[0].split("total=")[1])

    last = pressure_us()
    start = prev = time.monotonic()
    while True:
        time.sleep(1)
        current = pressure_us()
        now = time.monotonic()
        pressure = (current - last) / (now - prev) / 1e4
        if pressure < 5 or now - start >= 20:
            return round(now - start, 3), round(pressure, 3)
        last, prev = current, now


def public_410k(tokens):
    """Match the longest replay's first prompt length using only public code."""
    src = tokens["long"]["t2_idx"]
    body = [tid for ids in tokens["long"].values() for tid in ids[128:-128]]
    needed = 410477 - len(src)
    copies, tail = divmod(needed, len(body))
    return src[:128] + body * copies + body[:tail] + src[128:]


def measure(output, cases, audit_logits, one_slot, native_cap=False, default_drafts=False, wait_cpu=False):
    from engine import Engine

    model = Path(os.environ["MODEL"])
    manifest, tokens = load_fixture()
    kv = manifest["kv_settings"]
    os.environ.update(
        FLASH_MAX_SEQS=str(kv["max_seqs"]),
        FLASH_KV_ARCHIVE_GB=str(kv["archive_gb"]),
        FLASH_GRAPH_MB=str(kv["graph_mb"]),
        QE_GEMM_TUNE="0",
    )
    if default_drafts:
        k_default = qwen4_default_k(model)
        if len(cases) != 1:
            raise ValueError("Use a fresh process per default case to isolate the lookup corpus")
        if audit_logits or one_slot or any(case.split("-")[-1] != str(k_default) for case in cases):
            raise ValueError(f"Default drafts require cases ending in -{k_default} without K=0 options")
    else:
        os.environ.update(FLASH_DFLASH="0", FLASH_LOOKUP="0", FLASH_BATCH_LOOKUP="0", FLASH_MTP_K="2")
        if native_cap:
            os.environ.pop("FLASH_BATCH_K1_N", None)
        else:
            os.environ["FLASH_BATCH_K1_N"] = "0"
    if one_slot:
        if any(not case.endswith("-1-0") for case in cases):
            raise ValueError("The one-slot history replay requires one session and K=0")
        os.environ.update(FLASH_MAX_SEQS="1", FLASH_MTP_K="0", FLASH_MOE_DN_1W="0")
    if "public410-1-0" in cases:
        if not one_slot:
            raise ValueError("public410 requires --one-slot")
        kv["pool_tokens"] = 475136
        os.environ["FLASH_KV_POOL_TOKENS"] = str(kv["pool_tokens"])
    # t2_idx is the public 10K input. Keep its complete chat template.
    long = manifest["scenarios"]["decode_sync"]["long"]["1"]["requests"][0]
    long.update(
        task_id="t2_idx", prompt_tokens=len(tokens["long"]["t2_idx"]), max_tokens=256
    )
    sha = hashlib.sha256(Path(os.environ["QE_LIB"]).read_bytes()).hexdigest()
    stops = read_stops(model)
    engine = Engine(str(model), devices="0", max_t=kv["pool_tokens"])
    try:
        ngram_pinned = engine.host_mem()["ngram_pinned"]
        read_experts = make_optional_readers(engine)["expert_cache_stats"]
        with output.open("x") as f:
            for case in cases:
                path, n, k = case.split("-")
                n, k = int(n), int(k)
                if path in ("solo", "long") and n != 1:
                    raise ValueError(case)
                cut = path.startswith("cut") and path[3:].isdigit()
                fixed = cut or case == "public410-1-0"
                if fixed:
                    if cut:
                        size = int(path[3:])
                        src = tokens["long"]["t2_idx"]
                        if not (one_slot and audit_logits and 16 <= size <= len(src)):
                            raise ValueError("cut<N> requires a public one-slot logit audit")
                        # Vary prefill length while retaining the chat suffix.
                        ids = src[: size - 16] + src[-16:]
                    else:
                        ids = public_410k(tokens)
                    scenario, tier = "decode_sync", path
                    tokens[tier] = {path: ids}
                    req = dict(long, task_id=path, prompt_tokens=len(ids), max_tokens=8 if cut else 512)
                    manifest["scenarios"][scenario][tier] = {"1": {"requests": [req]}}
                elif path == "prefix":
                    scenario, tier = "prefix_reuse", "prefix"
                elif path in ("solo", "batch", "long", "batchlong"):
                    scenario = "decode_sync"
                    tier = "long" if path in ("long", "batchlong") else "short"
                else:
                    raise ValueError(case)
                if wait_cpu:
                    delay, pressure = wait_for_cpu()
                wait_start = thread_wait_ns()
                trial = run_trial(
                    engine,
                    manifest,
                    tokens,
                    scenario=scenario,
                    tier=tier,
                    arm="native_step" if path in ("solo", "long") else "native_step_batch",
                    k=k,
                    n=n,
                    repeat=0,
                    order_label="forward",
                    stop_policy="ignore_eos_to_max_tokens" if fixed else "eos_or_max_tokens",
                    stops=stops,
                    audit_logits=audit_logits,
                    default_drafts=default_drafts,
                    sync_fn=maybe_sync_device,
                )
                wait_end = thread_wait_ns()
                requests = trial["requests"]
                steps = trial["steps"]
                run = trial["run"]
                if run["proposed_drafts_basis"] != "qe_draft_stats":
                    raise RuntimeError("Need native draft counters for comparison")
                ms = run["total_duration_ms"] - run["decode_start_ms"]
                out = sum(r["output_tokens"] for r in requests)
                full = [r["step_ms"] for r in steps if r["active_segments"] == n]
                prefill = sum(r["prefill_ms"] for r in trial["prefills"])
                prompt = sum(r["prompt_tokens"] for r in requests)
                cached = sum(r["cached_tokens"] for r in requests)
                # The shared decode interval starts after the last serial admission.
                rates = []
                for r in requests:
                    elapsed = r["arrival_ms"] + r["e2e_ms"] - run["decode_start_ms"]
                    count = r["output_tokens"] - 1
                    rates.append(round(1000 * count / elapsed, 3) if count else 0.0)
                # Successful starts reset counters. All starts precede decode.
                experts = read_experts()
                record = dict(
                    case=case,
                    lib=sha,
                    prompt=prompt,
                    output=out,
                    cached=cached,
                    prefill_ms=round(prefill, 4),
                    prefill_tps=round(1000 * (prompt - cached) / prefill, 3),
                    direct_ttft_ms=round(median(r["ttft_ms"] for r in requests), 4),
                    decode_ms=round(ms, 4),
                    decode_tps=round(1000 * (out - n) / ms, 3),
                    session_tps=rates,
                    thread_wait_ms=(
                        round((wait_end - wait_start) / 1e6, 4)
                        if wait_start is not None and wait_end is not None else None
                    ),
                    full_step_ms=median(full),
                    steps=len(steps),
                    accepted=sum(r["accepted_drafts"] for r in requests),
                    proposed=sum(r["proposed_drafts"] for r in requests),
                    misses=experts["dec_miss"],
                    resident=experts["resident"],
                    cold_groups=experts["ncold"],
                    ngram_pinned=ngram_pinned,
                    inputs=[
                        sha256_ids(tokens[tier][path]) if fixed else manifest["tokens_file_sha256"],
                        run["sampling"],
                        [r["task_id"] for r in requests],
                    ],
                    outputs=[r["output_sha256"] for r in requests],
                    logits=[r["logit_row_sha256"] for r in requests]
                    if audit_logits
                    else None,
                    prefixes=[r["cached_tokens"] for r in requests],
                    drafts=[
                        [r["accepted_drafts"], r["proposed_drafts"]] for r in requests
                    ],
                    shape=[[r["active_segments"], r["tokens_out"]] for r in steps],
                )
                if wait_cpu:
                    record.update(admission_delay_s=delay, admission_cpu_psi_pct=pressure)
                if one_slot:
                    record["one_slot"] = True
                if default_drafts:
                    record["default_drafts"] = True
                if native_cap or default_drafts:
                    record["native_cap"] = True
                print(json.dumps(record), file=f, flush=True)
                print(case, record["prompt"], out, record["decode_tps"], flush=True)
    finally:
        engine.close()


def report(paths):
    ref = {}
    expected_cases = []
    writer = csv.writer(sys.stdout, lineterminator="\n")
    checks = ["inputs", "outputs", "logits", "prefixes", "drafts", "shape"]
    columns = None
    for path in paths:
        cases = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["case"]
            cases.append(key)
            if path == paths[0] and key not in ref:
                ref[key] = row.copy()
                same = [""] * len(checks)
            else:
                if key not in ref:
                    raise ValueError(f"{key} missing in reference {paths[0]}")
                if row.get("ngram_pinned") != ref[key].get("ngram_pinned"):
                    raise ValueError(f"Different n-gram placement in {path}")
                if row.get("default_drafts") != ref[key].get("default_drafts"):
                    raise ValueError(f"Different draft settings in {path}")
                same = [
                    ""
                    if row[c] is None and ref[key][c] is None
                    else int(row[c] == ref[key][c])
                    for c in checks
                ]
            for c in checks:
                del row[c]
            if columns is None:
                columns = list(row)
                writer.writerow(["run", *columns, *["same_" + c for c in checks]])
            if row.keys() != set(columns):
                raise ValueError(f"Inconsistent fields in {path}")
            writer.writerow([path.stem, *(row[c] for c in columns), *same])
        if path == paths[0]:
            expected_cases = cases
        if not cases or cases != expected_cases:
            raise ValueError(f"Incomplete or reordered cases in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    run = sub.add_parser("run")
    run.add_argument("output", type=Path)
    run.add_argument(
        "--one-slot",
        action="store_true",
        help="Use the 96-turn replay's K=0, slot count and MoE reduction settings",
    )
    run.add_argument(
        "--audit-logits", action="store_true", help="Untimed solo K=0 checks only"
    )
    run.add_argument(
        "--default-drafts", action="store_true",
        help="Use Qwen4's server draft count and leave the drafter, lookup and batch cap at their defaults",
    )
    run.add_argument(
        "--native-cap", action="store_true",
        help="Keep Qwen4's default one-draft cap from four concurrent sessions",
    )
    run.add_argument(
        "--wait-cpu", action="store_true",
        help="On Linux, wait up to 20 s for a second below 5%% CPU pressure before each case",
    )
    run.add_argument(
        "cases", nargs="+", help="solo-1-1, batch-8-1, long-1-1, batchlong-8-1, prefix-8-1, cut2369-1-0 or public410-1-0"
    )
    sub.add_parser("report").add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        measure(args.output, args.cases, args.audit_logits, args.one_slot, args.native_cap, args.default_drafts, args.wait_cpu)
    else:
        report(args.paths)
