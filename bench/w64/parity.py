#!/usr/bin/env python3
"""Compare two ab.py result files request by request (greedy parity of the speculative path).

usage: parity.py base.json cand.json
Same scenarios/conc/repeats in both (ab.py keeps that order). Exit 1 on a difference.
"""
import json, sys


def key(g, i):
    return "%s/c%d/#%d" % (g["scenario"], g["concurrency"], i)


def texts(rec):
    out = {}
    for g in rec["groups"]:
        for i, r in enumerate(g["requests"]):
            out[key(g, i)] = r.get("text", "")
    return out


def main():
    a = json.load(open(sys.argv[1]))
    b = json.load(open(sys.argv[2]))
    ta, tb = texts(a), texts(b)
    if set(ta) != set(tb):
        print("different request sets: %d vs %d" % (len(ta), len(tb)))
        return 1
    bad = 0
    same = 0
    for k in ta:
        x, y = ta[k], tb[k]
        if x == y:
            same += 1
            continue
        bad += 1
        i = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
        print("DIFF %-22s len %d vs %d, first at %d" % (k, len(x), len(y), i))
        print("   base: ...%r" % x[max(0, i - 40):i + 60])
        print("   cand: ...%r" % y[max(0, i - 40):i + 60])
    print("%s: %d identical, %d different of %d requests" % (sys.argv[2], same, bad, len(ta)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
