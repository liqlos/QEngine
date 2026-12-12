#!/usr/bin/env python3
"""Replies must belong to their own request: distinct prompts of 20-300 KB, a sequential reference first, then many concurrent rounds.
  python3 bench/stress/crosstalk.py --out /tmp/xt [--env QE_PREP_THREAD_BYTES=0]"""
import argparse
import json
import os
import random
import sys
import threading
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stress  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/qe-xt")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--rounds", type=int, default=250)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import subprocess
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", os.path.join(a.out, "fake_engine.so"), os.path.join(stress.HERE, "fake_engine.c")])
    import make_scripts
    make_scripts.build(stress.MODEL, a.out)
    stress.CATALOG.extend(json.load(open(os.path.join(a.out, "catalog.json"))))
    stress.OUT = a.out
    srv = stress.Server(a.out, dict(kv.split("=", 1) for kv in a.env), 5, 0)
    assert srv.start()
    rng = random.Random(5)
    bodies = []
    for i in range(14):
        words = rng.choice([800, 3000, 6000, 12000])
        msgs = [{"role": "system", "content": stress.system_text(rng, "/w/%d" % i)},
                {"role": "user", "content": "Task %d: %s" % (i, stress.lorem(rng, words))}]
        bodies.append({"model": "local", "messages": msgs, "max_tokens": 4096, "tools": stress.tool_defs_openai(), "stream": False})
    ref = []
    for b in bodies:
        r = httpx.post(stress.BASE + "/v1/chat/completions", json=b, timeout=120).json()
        ref.append(json.dumps(r["choices"][0]["message"].get("content") or r["choices"][0]["message"].get("tool_calls")))
    print("distinct reference replies:", len(set(ref)), "of", len(ref), "sizes KB:", [len(json.dumps(b)) // 1024 for b in bodies])
    bad = []
    done = [0]

    def worker(seed):
        r2 = random.Random(seed)
        c = httpx.Client(timeout=120)
        while done[0] < a.rounds:
            done[0] += 1
            i = r2.randrange(len(bodies))
            b = dict(bodies[i], stream=r2.random() < 0.5)
            if b["stream"]:
                txt, calls = [], ""
                with c.stream("POST", stress.BASE + "/v1/chat/completions", json=b) as r:
                    if r.status_code != 200:
                        continue
                    for ln in r.iter_lines():
                        if ln.startswith("data:") and "[DONE]" not in ln:
                            for ch in json.loads(ln[5:]).get("choices") or []:
                                txt.append((ch["delta"].get("content") or ""))
                                for tc in ch["delta"].get("tool_calls") or []:
                                    calls += (tc.get("function") or {}).get("name") or ""
                got = "".join(txt)
                exp = json.loads(ref[i])
                ok = (got == exp) if isinstance(exp, str) else (exp[0]["function"]["name"] in calls and not got)
            else:
                r = c.post(stress.BASE + "/v1/chat/completions", json=b)
                if r.status_code != 200:
                    continue
                m = r.json()["choices"][0]["message"]
                ok = json.dumps(m.get("content") or m.get("tool_calls")) == ref[i] or (m.get("tool_calls") and json.loads(ref[i]) and
                                                                                        isinstance(json.loads(ref[i]), list) and m["tool_calls"][0]["function"]["name"] == json.loads(ref[i])[0]["function"]["name"])
            if not ok:
                bad.append((i, "stream" if b["stream"] else "plain"))
    th = [threading.Thread(target=worker, args=(s,)) for s in range(a.threads)]
    [t.start() for t in th]
    [t.join() for t in th]
    srv.stop(15)
    print("%s crosstalk rounds=%d wrong=%d %s" % ("FAIL" if bad else "PASS", a.rounds, len(bad), bad[:10]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
