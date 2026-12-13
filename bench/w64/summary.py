#!/usr/bin/env python3
"""Markdown table over bench/w64/results/*.json: per-stream tok/s at c=1, aggregate at c=4, lookup counters."""
import glob, json, os, re, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SCEN = ("edit", "edit2", "repeat", "fresh", "tool")

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def main():
    names = sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(OUT + "/*.json"))
    print("| arm | " + " | ".join("%s c1" % s for s in SCEN) + " | " + " | ".join("%s c4" % s for s in SCEN) + " | lookup (last lkstats line) |")
    print("|---|" + "---|" * (2 * len(SCEN) + 1))
    for n in names:
        d = load(os.path.join(OUT, n + ".json"))
        if not d or "groups" not in d:
            continue
        c1 = {g["scenario"]: g.get("per_stream_tok_s") for g in d["groups"] if g["concurrency"] == 1}
        c4 = {g["scenario"]: g.get("agg_tok_s") for g in d["groups"] if g["concurrency"] == 4}
        cell = lambda v: ("%.0f" % v) if v else "-"
        lk = (d.get("lkstats") or [""])[-1]
        m = re.search(r"picks=([0-9]+).*?offered=([0-9]+) accepted=([0-9]+) accept_rate=([0-9.]+) rows/step=([0-9.]+) match_mean=([0-9.]+) match_max=([0-9]+)", lk)
        note = ("picks %s, acc %.3f, rows/step %s, match %s..%s" % (m.group(1), float(m.group(4)), m.group(5), m.group(6), m.group(7))) if m else "-"
        print("| %s | %s | %s | %s |" % (n, " | ".join(cell(c1.get(s)) for s in SCEN),
                                          " | ".join(cell(c4.get(s)) for s in SCEN), note))


if __name__ == "__main__":
    main()
