#!/usr/bin/env python3
"""At the first diverging token, show the chosen token and its alternatives with logprobs in both arms."""
import json, sys

a = json.load(open(sys.argv[1]))["groups"][0]["requests"][0]
b = json.load(open(sys.argv[2]))["groups"][0]["requests"][0]
la, lb = a.get("lps") or [], b.get("lps") or []
print("tokens with logprobs: %d vs %d" % (len(la), len(lb)))
n = min(len(la), len(lb))
for i in range(n):
    if la[i]["t"] != lb[i]["t"]:
        break
else:
    print("same token sequence (no divergence in the logprob range)")
    sys.exit(0)
print("first divergence at token %d" % i)
for name, l in ((sys.argv[1], la), (sys.argv[2], lb)):
    e = l[i]
    top = " | ".join("%r %.3f" % (t, lp) for t, lp in (e.get("top") or [])[:3])
    prev = "".join(x["t"] for x in l[max(0, i - 6):i]).replace("\n", "\\n")
    print("  %-28s prev=%r chosen=%r lp=%.3f  top3: %s" % (name.split("/")[-1], prev, e["t"], e["l"], top))
