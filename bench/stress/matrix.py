#!/usr/bin/env python3
"""Every off-switch of the lk7c server side (and the on-switches) still serves: a short stress run per combination, one verdict line each.
  python3 bench/stress/matrix.py --minutes 1.5 --out /tmp/stress-matrix"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = ["QE_FINISH_WAIT=0", "QE_ENV_PIN=0", "QE_CANON_LITERALS=0", "QE_OUTBOX_BATCH=0", "QE_PREP_THREAD_BYTES=0", "QE_SWITCH_INTERVAL_S=0"]
COMBOS = [("baseline", []), ("all-off", OFF), ("effort-tail-on", ["QE_EFFORT_TAIL=1"]), ("evict-floor", ["FLASH_EVICT_MIN_IDLE_S=900"]),
          ("evict-floor+all-off", ["FLASH_EVICT_MIN_IDLE_S=900"] + OFF), ("no-hoststats", ["QE_HOSTSTATS_S=0"]),
          ("prep-always", ["QE_PREP_THREAD_BYTES=1"]), ("no-corpus-file", ["QE_CORPUS_FILE="])] + [(o.split("=")[0], [o]) for o in OFF]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=1.5)
    ap.add_argument("--out", default="/tmp/qe-stress-matrix")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    bad = 0
    for name, env in COMBOS:
        if a.only and name not in a.only.split(","):
            continue
        out = os.path.join(a.out, name)
        cmd = [sys.executable, os.path.join(HERE, "stress.py"), "--minutes", str(a.minutes), "--convs", "6", "--restart-every", str(a.minutes / 2.5), "--out", out]
        for e in env:
            cmd += ["--env", e]
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            s = json.load(open(os.path.join(out, "summary.json")))
            n = sum(v for k, v in s["counts"].items() if k.startswith("replies_"))
            kinds = sorted({v["kind"] for v in s["violations"]})
        except Exception:
            n, kinds = 0, ["no summary: " + r.stdout[-200:]]
        ok = r.returncode == 0 and n > 10
        bad += not ok
        print("%s %-26s replies=%d violations=%s" % ("PASS" if ok else "FAIL", name, n, ",".join(kinds) or "none"), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
