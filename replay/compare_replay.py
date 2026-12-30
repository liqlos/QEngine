"""Compare public timings of identical, verified single-card replay runs."""
import argparse
import csv
import json
from pathlib import Path
import sys


def read_run(path, block):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    rows = [r for r in rows if r["block"] == block]
    if len(rows) < 2 or [r["turn"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path} needs a complete sequence of at least two turns")
    if any(r["fixed"] or r["scores"] or r.get("head_rows") or r.get("vocab_rows") or r.get("profile") or "ptest" in r["arm"] for r in rows):
        raise ValueError(f"{path} contains diagnostic timings")
    settings = ("arm", "case", "gpu", "pool", "library", "draft_k", "graph_mb", "archive_gb", "plain", "idx_rows", "lend", "reuse", "big", "touch", "waves", "w8", "stage_mb", "chunks")
    if any(r.get(k) != rows[0].get(k) for r in rows for k in settings):
        raise ValueError(f"{path} mixes experiments")
    return rows


def measure(rows):
    steps = sum(r["output"] - 1 for r in rows)
    return {
        "total_s": sum(r["total_ms"] for r in rows) / 1000,
        "first_ttft_s": rows[0]["ttft_ms"] / 1000,
        "warm_s": sum(r["total_ms"] for r in rows[1:]) / 1000,
        "warm_ttft_s": sum(r["ttft_ms"] for r in rows[1:]) / 1000,
        "decode_tps": steps * 1000 / sum(r["decode_ms"] for r in rows),
    }


def compare(native, run):
    fields = ("case", "pool", "turn", "prompt", "cached", "new", "cap", "output", "stop")
    for k in ("gpu", "archive_gb", "draft_k"):
        if native[0].get(k) != run[0].get(k):
            raise ValueError(f"different {k}")
    if native[0]["arm"] == "stock":
        if not all(r["checked"] for r in native):
            raise ValueError("stock kernels have no token reference")
        for key in ("library", "idx_rows", "graph_mb", "plain", "lend", "reuse", "big", "touch", "waves", "w8", "stage_mb", "chunks"):
            if native[0].get(key) != run[0].get(key):
                raise ValueError(f"stock comparison changed {key}")
    elif native[0]["arm"] != "native":
        raise ValueError("expected native or stock as baseline")
    if not all(r["checked"] for r in run):
        raise ValueError("expected candidate verified against a token file")
    for a, b in zip(native, run, strict=True):
        if any(a[f] != b[f] for f in fields):
            raise ValueError(f"different workload or GPU at turn {a['turn']}")
    ref = measure(native)
    obs = measure(run)
    result = dict(prompt=run[0]["prompt"], turns=len(run), output=sum(r["output"] for r in run))
    for k in ref:
        ratio = obs[k] / ref[k] if k == "decode_tps" else ref[k] / obs[k]
        result.update({k + "_base": round(ref[k], 3), k: round(obs[k], 3),
                       k + "_speedup_pct": round((ratio - 1) * 100, 2)})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path, nargs="+")
    p.add_argument("--base-block", type=int, default=0)
    p.add_argument("--block", type=int, default=0)
    args = p.parse_args()
    native = read_run(args.baseline, args.base_block)
    writer = None
    for path in args.candidate:
        row = dict(baseline=args.baseline.name, candidate=path.name,
                   **compare(native, read_run(path, args.block)))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
