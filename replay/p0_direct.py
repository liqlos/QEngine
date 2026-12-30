"""Direct QEngine P0 runner for decode_sync, staggered, and prefix_reuse scenarios.

Consumes a frozen p0-coding-v1 fixture with exact token IDs, enforces the
pinned KV and sampling settings, emits unified sm86.p0_run.v1 JSONL records
with explicit request_id keys, and optionally checks exact token IDs, cache
boundaries, accepted drafts, and full logit row hashes against a reference.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "replay") not in sys.path:
    sys.path.insert(0, str(ROOT / "replay"))

from p0_fixture import DEFAULT_MANIFEST, load_fixture, sha256_ids  # noqa: E402

SCHEMA = "sm86.p0_run.v1"
DIRECT_SCENARIOS = ("decode_sync", "staggered", "prefix_reuse")
ARMS = ("native_step", "native_step_batch", "fast_step_batch")


def make_request_id(
    scenario: str, tier: str, arm: str, k: int, n: int, repeat: int, order: int, task_id: str
) -> str:
    return f"direct:{scenario}:{tier}:{arm}:k{k}:n{n}:r{repeat}:s{order}:{task_id}"


def read_stops(model_dir: Path) -> set[int]:
    cfg = json.loads((model_dir / "generation_config.json").read_text("utf-8"))
    eos = cfg["eos_token_id"]
    return set(eos if isinstance(eos, list) else [eos])


def make_logit_reader(engine: Any) -> Any:
    """Return a callable returning SHA-256 hex of the current full FP32 logit row."""
    read = engine.lib.qe_debug_logits
    read.argtypes = [C.c_void_p, C.c_void_p]
    read.restype = C.c_int
    vocab = engine.vocab()
    buf = (C.c_float * vocab)()

    def digest_row() -> str:
        got = read(engine.h, buf)
        if got != vocab:
            raise RuntimeError(f"incomplete qe_debug_logits row: {got} != {vocab}")
        return hashlib.sha256(bytes(buf)).hexdigest()

    return digest_row


def qwen4_default_k(model: str | Path) -> int:
    """Use the same requested K as the Qwen4 server. The engine can vary verification width."""
    from model_profile import Profile

    overrides = [key for key in ("FLASH_MTP_K", "FLASH_DFLASH", "FLASH_LOOKUP", "FLASH_LK_DFL",
                                 "FLASH_BATCH_LOOKUP", "FLASH_BATCH_K1_N") if key in os.environ]
    if overrides:
        raise ValueError(f"Unset draft overrides for the default run: {', '.join(overrides)}")
    profile = Profile(str(model))
    if not getattr(profile, "q35", False) or profile.defaults["mtp_k"] <= 0:
        raise ValueError("Expected a Qwen4 checkpoint with drafting enabled")
    return profile.defaults["mtp_k"]


def make_optional_readers(engine: Any) -> dict[str, Any]:
    """Bind optional stock and telemetry271 C API counters when exported."""
    lib = getattr(engine, "lib", None)
    readers: dict[str, Any] = {
        "draft_stats": None,
        "expert_cache_stats": None,
        "last_batch": None,
    }
    if lib is None:
        return readers

    fn_draft = getattr(lib, "qe_draft_stats", None)
    if fn_draft is not None:
        fn_draft.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_longlong)]
        fn_draft.restype = None

        def read_draft(slot: int) -> tuple[int, int, int, int, int]:
            arr = (C.c_longlong * 5)()
            fn_draft(engine.h, int(slot), arr)
            return tuple(int(arr[i]) for i in range(5))  # type: ignore[return-value]

        readers["draft_stats"] = read_draft

    fn_ec = getattr(lib, "qe_expert_cache_stats", None)
    if fn_ec is not None:
        fn_ec.argtypes = [C.c_void_p, C.POINTER(C.c_longlong)]
        fn_ec.restype = None

        def read_ec() -> dict[str, int]:
            arr = (C.c_longlong * 11)()
            fn_ec(engine.h, arr)
            return {
                "dec_steps": int(arr[0]),
                "dec_touch": int(arr[1]),
                "dec_miss": int(arr[2]),
                "copies": int(arr[3]),
                "resident": int(arr[4]),
                "ncold": int(arr[5]),
                "live_slots": int(arr[6]),
                "slots": int(arr[7]),
                "pf_touch": int(arr[8]),
                "pf_miss": int(arr[9]),
                "p90_miss": int(arr[10]),
            }

        readers["expert_cache_stats"] = read_ec

    fn_batch = getattr(lib, "qe_debug_last_batch", None)
    if fn_batch is not None:
        fn_batch.argtypes = [C.c_void_p, C.POINTER(C.c_longlong)]
        fn_batch.restype = C.c_int

        def read_last_batch() -> dict[str, int]:
            arr = (C.c_longlong * 6)()
            got = int(fn_batch(engine.h, arr))
            if got != 6:
                raise RuntimeError(f"unexpected qe_debug_last_batch count: {got}")
            return {
                "active_segments": int(arr[0]),
                "verify_rows": int(arr[1]),
                "kb": int(arr[2]),
                "launch_groups": int(arr[3]),
                "fast_eligible": int(arr[4]),
                "launch_seq": int(arr[5]),
            }

        readers["last_batch"] = read_last_batch

    return readers


def maybe_sync_device() -> None:
    try:
        rt = C.CDLL("libcudart.so.13")
        if rt.cudaDeviceSynchronize() != 0:
            raise RuntimeError("cudaDeviceSynchronize failed")
    except OSError:
        pass


def run_trial(
    engine: Any,
    manifest: dict[str, Any],
    tokens_by_tier: dict[str, dict[str, list[int]]],
    *,
    scenario: str,
    tier: str,
    arm: str,
    k: int,
    n: int,
    repeat: int,
    order_label: str,
    stop_policy: str,
    stops: set[int],
    audit_logits: bool = False,
    default_drafts: bool = False,
    sync_fn: Any = None,
    clock_ns: Any = time.perf_counter_ns,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one deterministic P0 scenario trial and return structured records."""
    if scenario not in DIRECT_SCENARIOS:
        raise ValueError(f"unsupported direct scenario: {scenario}")
    if arm not in ARMS:
        raise ValueError(f"unsupported arm: {arm}")
    if arm == "native_step" and n != 1:
        raise ValueError("native_step only applies to single-session (n=1) runs")
    if audit_logits and (n != 1 or k != 0):
        raise ValueError(
            "qe_debug_logits only returns the last head row; audit_logits requires n=1 and k=0"
        )

    entry = manifest["scenarios"][scenario][tier][str(n)]
    reqs = entry["requests"]
    ignore_eos = stop_policy == "ignore_eos_to_max_tokens"
    has_ignore_eos_api = "qe_set_ignore_eos" in getattr(engine, "fns", ())
    effective_stop_policy = (
        "ignore_eos_to_max_tokens"
        if (ignore_eos and has_ignore_eos_api)
        else "eos_or_max_tokens"
    )
    sampling = manifest["sampling"]
    seed_base = int(sampling["seed"])
    logit_reader = make_logit_reader(engine) if audit_logits else None
    readers = make_optional_readers(engine)
    read_draft = readers["draft_stats"]
    read_ec = readers["expert_cache_stats"]
    read_last_batch = readers["last_batch"]

    if hasattr(engine, "reset"):
        engine.reset()
    if sync_fn:
        sync_fn()

    # Prefix-reuse warmup: populate KV cache with shared_prefix_ids once.
    warmup_cached = None
    if scenario == "prefix_reuse":
        first_task_id = reqs[0]["task_id"]
        plen = manifest["tiers"]["prefix"]["shared_prefix_tokens"]
        shared_ids = tokens_by_tier["prefix"][first_task_id][:plen]
        engine.set_sampling(0.0, seed=seed_base)
        _, warmup_cached, wslot = engine.start(shared_ids, k=k, affinity=9000)
        engine.release(wslot)
        if sync_fn:
            sync_fn()

    ec_before = read_ec() if read_ec is not None else None
    states: dict[int, dict[str, Any]] = {}
    pending = list(reqs)
    active: dict[int, int] = {}  # slot -> req order
    steps: list[dict[str, Any]] = []
    prefills: list[dict[str, Any]] = []
    trial_start_ns = clock_ns()

    def finish(slot: int) -> None:
        state = states[active[slot]]
        if read_draft is not None:
            state["draft_stats_end"] = read_draft(slot)
        engine.release(slot)
        del active[slot]
        if default_drafts:
            ids = state["output_ids"]
            engine.add_corpus(ids[:-1] if not ignore_eos and ids[-1] in stops else ids)

    def admit(req: dict[str, Any]) -> None:
        idx = req["order"]
        task_id = req["task_id"]
        prompt_ids = tokens_by_tier[tier][task_id]
        req_id = make_request_id(scenario, tier, arm, k, n, repeat, idx, task_id)
        admit_start_ns = clock_ns()

        engine.set_sampling(
            float(sampling["temperature"]),
            top_p=float(sampling["top_p"]),
            top_k=int(sampling["top_k"]),
            min_p=float(sampling["min_p"]),
            seed=seed_base + idx,
        )
        first_tok, cached, slot = engine.start(prompt_ids, k=k, affinity=1000 + idx)
        if slot in active or first_tok < 0:
            raise RuntimeError(f"invalid start for {req_id}: slot={slot}, tok={first_tok}")
        if not default_drafts and hasattr(engine, "set_no_lookup"):
            engine.set_no_lookup(slot)
        if hasattr(engine, "set_ignore_eos") and has_ignore_eos_api:
            engine.set_ignore_eos(slot, ignore_eos)
        if hasattr(engine, "set_limit"):
            engine.set_limit(slot, req["max_tokens"] - 1)
        admit_end_ns = clock_ns()
        prefill_cost_ms = (admit_end_ns - admit_start_ns) / 1e6

        # Attribute this prefill's execution duration as prefill_wait_ms to every
        # already-active decoding slot interrupted by this admission.
        interrupted = list(active.values())
        for other_idx in interrupted:
            states[other_idx]["prefill_wait_ms"] += prefill_cost_ms
        prefills.append(
            {
                "type": "prefill",
                "request_id": req_id,
                "task_id": task_id,
                "t_start_ms": round((admit_start_ns - trial_start_ns) / 1e6, 4),
                "t_end_ms": round((admit_end_ns - trial_start_ns) / 1e6, 4),
                "prefill_ms": round(prefill_cost_ms, 4),
                "prompt_tokens": len(prompt_ids),
                "cached_tokens": int(cached),
                "interrupted_slots": len(interrupted),
            }
        )

        first_logit_sha = logit_reader() if logit_reader else None
        active[slot] = idx
        states[idx] = {
            "request_id": req_id,
            "order": idx,
            "task_id": task_id,
            "arrival_ms": req["arrival_ms"],
            "admission_index": len(states),
            "admit_start_ms": (admit_start_ns - trial_start_ns) / 1e6,
            "first_token_ms": (admit_end_ns - trial_start_ns) / 1e6,
            "last_token_ms": (admit_end_ns - trial_start_ns) / 1e6,
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": int(cached),
            "expected_cached_tokens": int(req["expected_cached_tokens"]),
            "max_tokens": int(req["max_tokens"]),
            "output_ids": [int(first_tok)],
            "itl_ms": [],
            "prefill_wait_ms": 0.0,
            "accepted_drafts": 0,
            "proposed_drafts": 0,
            "draft_stats_start": read_draft(slot) if read_draft is not None else None,
            "draft_stats_end": None,
            "logit_row_sha256": [first_logit_sha] if first_logit_sha is not None else None,
            "done": False,
        }
        if len(states[idx]["output_ids"]) >= req["max_tokens"] or (
            not ignore_eos and first_tok in stops
        ):
            states[idx]["done"] = True
            states[idx]["e2e_end_ms"] = (admit_end_ns - trial_start_ns) / 1e6
            finish(slot)

    def drain_due_arrivals(now_ms: float) -> None:
        nonlocal pending
        still_waiting = []
        for req in pending:
            if scenario == "staggered":
                if req["arrival_ms"] <= now_ms or not active:
                    admit(req)
                else:
                    still_waiting.append(req)
            else:
                admit(req)
        pending = still_waiting

    # Initial admissions: all requests for decode_sync/prefix_reuse, due ones for staggered.
    drain_due_arrivals(0.0)
    if sync_fn:
        sync_fn()
    decode_start_ns = clock_ns()

    step_index = 0
    current_slot = None
    try:
        while active or pending:
            now_ms = (clock_ns() - trial_start_ns) / 1e6
            if pending:
                drain_due_arrivals(now_ms)
            if not active:
                continue

            slots = list(active.keys())
            use_single_step = (arm == "native_step" or default_drafts) and len(slots) == 1
            selected_path = "step" if use_single_step else "step_batch"

            # Exact verification rows can only be queried when spec_io is populated.
            verify_rows = len(slots) * (1 + k) if k > 0 else len(slots)
            verify_rows_exact = k == 0

            t0 = clock_ns()
            if use_single_step:
                if (not default_drafts or slots[0] != current_slot) and hasattr(engine, "resume"):
                    engine.resume(slots[0])
                current_slot = slots[0]
                batch_out = [engine.step()]
            else:
                current_slot = None
                batch_out = engine.step_batch(slots)
            t1 = clock_ns()
            step_ms = (t1 - t0) / 1e6
            step_end_ms = (t1 - trial_start_ns) / 1e6

            batch_info = (
                read_last_batch()
                if (read_last_batch is not None and not use_single_step)
                else None
            )
            if batch_info is not None:
                active_segments_step = batch_info["active_segments"]
                verify_rows = batch_info["verify_rows"]
                verify_rows_exact = True
                fast_eligible = batch_info["fast_eligible"]
                launch_groups = batch_info["launch_groups"]
            else:
                active_segments_step = len(slots)
                fast_eligible = None
                launch_groups = None

            if len(batch_out) != len(slots):
                raise RuntimeError(
                    f"step output count mismatch: {len(batch_out)} != {len(slots)}"
                )

            step_tokens = 0
            step_accepted = 0
            step_proposed = 0
            to_release = []
            for slot, row in zip(slots, batch_out):
                idx = active[slot]
                st = states[idx]
                if not row:
                    raise RuntimeError(f"empty step output for {st['request_id']}")
                prev_ms = st["last_token_ms"]
                st["itl_ms"].append(step_end_ms - prev_ms)
                st["last_token_ms"] = step_end_ms

                remaining = st["max_tokens"] - len(st["output_ids"])
                if default_drafts and len(row) > remaining:
                    raise RuntimeError("draft step exceeded the request limit")
                accepted_here = max(0, len(row) - 1)
                proposed_here = min(k, max(0, remaining - 1)) if k > 0 else 0
                st["accepted_drafts"] += accepted_here
                st["proposed_drafts"] += proposed_here
                step_accepted += accepted_here
                step_proposed += proposed_here

                for pos, tok in enumerate(row):
                    st["output_ids"].append(int(tok))
                    step_tokens += 1
                    if st["logit_row_sha256"] is not None:
                        st["logit_row_sha256"].append(logit_reader())
                    if len(st["output_ids"]) >= st["max_tokens"] or (
                        not ignore_eos and tok in stops
                    ):
                        if default_drafts and pos + 1 < len(row):
                            keep = st["prompt_tokens"] + len(st["output_ids"]) - 1
                            if not engine.trim(slot, keep):
                                raise RuntimeError("cannot trim past EOS")
                        st["done"] = True
                        st["e2e_end_ms"] = step_end_ms
                        to_release.append(slot)
                        break

            for slot in to_release:
                finish(slot)

            steps.append(
                {
                    "type": "step",
                    "step": step_index,
                    "t_ms": step_end_ms,
                    "active_segments": active_segments_step,
                    "verify_rows": verify_rows,
                    "verify_rows_exact": verify_rows_exact,
                    "fast_eligible": fast_eligible,
                    "launch_groups": launch_groups,
                    "selected_path": selected_path,
                    "step_ms": step_ms,
                    "tokens_out": step_tokens,
                    "accepted_drafts": step_accepted,
                    "proposed_drafts": None if default_drafts else step_proposed,
                    "draft_ms": None,
                    "verify_ms": None,
                    "expert_misses": None,
                    "pcie_h2d_bytes": None,
                }
            )
            step_index += 1

        if sync_fn:
            sync_fn()
    finally:
        for slot in list(active):
            engine.release(slot)

    trial_end_ns = clock_ns()
    ec_after = read_ec() if read_ec is not None else None
    ec_delta = None
    if ec_before is not None and ec_after is not None:
        ec_delta = {
            "dec_steps": ec_after["dec_steps"] - ec_before["dec_steps"],
            "dec_touch": ec_after["dec_touch"] - ec_before["dec_touch"],
            "dec_miss": ec_after["dec_miss"] - ec_before["dec_miss"],
            "copies": ec_after["copies"] - ec_before["copies"],
            "pf_touch": ec_after["pf_touch"] - ec_before["pf_touch"],
            "pf_miss": ec_after["pf_miss"] - ec_before["pf_miss"],
            "resident": ec_after["resident"],
            "ncold": ec_after["ncold"],
            "live_slots": ec_after["live_slots"],
            "slots": ec_after["slots"],
            "p90_miss": ec_after["p90_miss"],
        }

    requests_out: list[dict[str, Any]] = []
    for req in reqs:
        st = states[req["order"]]
        out_ids = st["output_ids"]
        e2e_ms = st["e2e_end_ms"] - st["arrival_ms"]
        ttft_ms = st["first_token_ms"] - st["arrival_ms"]
        ds0 = st["draft_stats_start"]
        ds1 = st["draft_stats_end"]
        if ds0 is not None and ds1 is not None:
            proposed_exact = (ds1[1] - ds0[1]) + (ds1[3] - ds0[3])
            accepted_exact = (ds1[2] - ds0[2]) + (ds1[4] - ds0[4])
            draft_basis = "qe_draft_stats"
        else:
            proposed_exact = st["proposed_drafts"]
            accepted_exact = st["accepted_drafts"]
            draft_basis = "upper_bound_k" if k > 0 else "none"
        requests_out.append(
            {
                "type": "request",
                "request_id": st["request_id"],
                "source": "direct",
                "scenario": scenario,
                "tier": tier,
                "arm": arm,
                "k": k,
                "n": n,
                "repeat": repeat,
                "order": order_label,
                "task_id": st["task_id"],
                "admission_index": st["admission_index"],
                "arrival_ms": st["arrival_ms"],
                "prompt_tokens": st["prompt_tokens"],
                "cached_tokens": st["cached_tokens"],
                "expected_cached_tokens": st["expected_cached_tokens"],
                "output_tokens": len(out_ids),
                "queue_wait_ms": 0.0,
                "prefill_wait_ms": round(st["prefill_wait_ms"], 4),
                "ttft_ms": round(ttft_ms, 4),
                "itl_ms": [round(x, 4) for x in st["itl_ms"]],
                "e2e_ms": round(e2e_ms, 4),
                "active_segments": None,
                "verify_rows": None,
                "selected_path": "step" if (arm == "native_step" and n == 1) else "step_batch",
                "draft_ms": None,
                "verify_ms": None,
                "expert_misses": None,
                "pcie_h2d_bytes": None,
                "accepted_drafts": accepted_exact,
                "proposed_drafts": proposed_exact,
                "proposed_drafts_basis": draft_basis,
                "output_sha256": sha256_ids(out_ids),
                "logit_row_sha256": (
                    hashlib.sha256("".join(st["logit_row_sha256"]).encode("ascii")).hexdigest()
                    if st["logit_row_sha256"] is not None
                    else None
                ),
            }
        )

    run_header = {
        "type": "run",
        "schema": SCHEMA,
        "source": "direct",
        "fixture_id": manifest["fixture_id"],
        "fixture_source_commit": manifest["source_commit"],
        "scenario": scenario,
        "tier": tier,
        "arm": arm,
        "k": k,
        "n": n,
        "repeat": repeat,
        "order": order_label,
        "stop_policy": stop_policy,
        "effective_stop_policy": effective_stop_policy,
        "proposed_drafts_basis": "qe_draft_stats" if read_draft is not None else ("upper_bound_k" if k > 0 else "none"),
        "verify_rows_exact_source": "qe_debug_last_batch" if read_last_batch is not None else "estimate",
        "expert_cache_delta": ec_delta,
        "kv_settings": manifest["kv_settings"],
        "engine_target": manifest["engine_target"],
        "sampling": sampling,
        "warmup_cached_tokens": warmup_cached,
        "decode_start_ms": round((decode_start_ns - trial_start_ns) / 1e6, 4),
        "total_duration_ms": round((trial_end_ns - trial_start_ns) / 1e6, 4),
        "prefill_count": len(prefills),
        "step_count": len(steps),
        "audit_logits": audit_logits,
        "metadata": metadata or {},
    }
    return {
        "run": run_header,
        "prefills": prefills,
        "steps": steps,
        "requests": requests_out,
    }


def write_trial_jsonl(trial: dict[str, Any], path: Path, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as f:
        f.write(json.dumps(trial["run"], separators=(",", ":")) + "\n")
        for pf in trial.get("prefills", []):
            f.write(json.dumps(pf, separators=(",", ":")) + "\n")
        for s in trial["steps"]:
            f.write(json.dumps(s, separators=(",", ":")) + "\n")
        for r in trial["requests"]:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def compare_with_reference(trial: dict[str, Any], ref_path: Path) -> list[str]:
    """Compare token hashes, cache hits, drafts, and logit hashes to reference JSONL."""
    ref_reqs: dict[str, dict[str, Any]] = {}
    for line in ref_path.read_text("utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("type") == "request":
            key = f"{rec['scenario']}:{rec['tier']}:n{rec['n']}:k{rec['k']}:{rec['task_id']}"
            ref_reqs[key] = rec

    mismatches: list[str] = []
    for rec in trial["requests"]:
        key = f"{rec['scenario']}:{rec['tier']}:n{rec['n']}:k{rec['k']}:{rec['task_id']}"
        ref = ref_reqs.get(key)
        if ref is None:
            mismatches.append(f"missing reference for {key}")
            continue
        for field in (
            "output_sha256",
            "output_tokens",
            "cached_tokens",
            "accepted_drafts",
            "proposed_drafts",
        ):
            if rec[field] != ref[field]:
                mismatches.append(f"{key}: {field} {rec[field]} != {ref[field]}")
        if ref.get("logit_row_sha256") != rec.get("logit_row_sha256"):
            mismatches.append(
                f"{key}: logit_row_sha256 {rec.get('logit_row_sha256')} != {ref.get('logit_row_sha256')}"
            )
    return mismatches


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--scenario", choices=DIRECT_SCENARIOS, required=True)
    p.add_argument("--tier", choices=("short", "long", "prefix"), required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--k", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--n", type=int, choices=(1, 2, 4, 8), required=True)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--order", choices=("forward", "reversed"), default="forward")
    p.add_argument(
        "--stop-policy",
        choices=("ignore_eos_to_max_tokens", "eos_or_max_tokens"),
        default="ignore_eos_to_max_tokens",
    )
    p.add_argument("--sm86-arm", default="", help="sm86 kernel selector string for fast_step_batch")
    p.add_argument("--audit-logits", action="store_true")
    p.add_argument("--check", type=Path, help="Verify outputs against reference JSONL")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--append", action="store_true")
    args = p.parse_args()

    manifest, tokens_by_tier = load_fixture(args.fixture)
    if args.scenario == "prefix_reuse" and args.tier != "prefix":
        raise SystemExit("prefix_reuse requires --tier prefix")
    if args.scenario != "prefix_reuse" and args.tier == "prefix":
        raise SystemExit("--tier prefix requires --scenario prefix_reuse")

    # Import QEngine server wrapper lazily so module tests work without GPU.
    from engine import Engine  # type: ignore

    model_dir = Path(os.environ["MODEL"])
    kv = manifest["kv_settings"]
    os.environ.setdefault("FLASH_MAX_SEQS", str(kv["max_seqs"]))
    os.environ.setdefault("FLASH_KV_ARCHIVE_GB", str(kv["archive_gb"]))
    os.environ.setdefault("FLASH_GRAPH_MB", str(kv["graph_mb"]))
    os.environ["FLASH_MTP_K"] = str(args.k)

    lib_path = os.environ.get("QE_LIB", "")
    lib_sha = (
        hashlib.sha256(Path(lib_path).read_bytes()).hexdigest()
        if lib_path and Path(lib_path).is_file()
        else None
    )
    env_snapshot = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("FLASH_", "QE_", "AB_", "SM86_")) or k == "CUDA_VISIBLE_DEVICES"
    }

    stops = read_stops(model_dir)
    # QEngine 2.7.1 sizes the shared KV pool from max_t, even for short prompts.
    max_t = kv["pool_tokens"]
    engine = Engine(str(model_dir), devices=os.environ.get("DEVICES", "0"), max_t=max_t)
    try:
        if args.arm == "fast_step_batch":
            if not args.sm86_arm:
                raise SystemExit("fast_step_batch requires --sm86-arm selector")
            from sweep import config  # type: ignore

            if engine.lib.sm86_arm(config(args.sm86_arm, 1, 0)) != 0:
                raise RuntimeError("sm86_arm selection failed")
        trial = run_trial(
            engine,
            manifest,
            tokens_by_tier,
            scenario=args.scenario,
            tier=args.tier,
            arm=args.arm,
            k=args.k,
            n=args.n,
            repeat=args.repeat,
            order_label=args.order,
            stop_policy=args.stop_policy,
            stops=stops,
            audit_logits=args.audit_logits,
            sync_fn=maybe_sync_device,
            metadata={
                "qe_lib": Path(lib_path).name if lib_path else None,
                "qe_lib_sha256": lib_sha,
                "sm86_arm": args.sm86_arm or None,
                "env": env_snapshot,
            },
        )
    finally:
        engine.close()

    write_trial_jsonl(trial, args.output, append=args.append)
    if args.check:
        mismatches = compare_with_reference(trial, args.check)
        if mismatches:
            raise SystemExit("REFERENCE MISMATCH:\n" + "\n".join(mismatches))
    print(f"wrote {args.output} ({len(trial['requests'])} requests, {len(trial['steps'])} steps)")


if __name__ == "__main__":
    main()
