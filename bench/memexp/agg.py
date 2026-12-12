import json, sys, statistics as st, glob, os
for d in sorted(glob.glob(os.path.expanduser("~/qe-bench/memexp/" + (sys.argv[1] if len(sys.argv) > 1 else "*")))):
    f = d + "/res.json"
    if not os.path.exists(f):
        continue
    R = json.load(open(f))["rows"]
    by = {}
    for r in R:
        if r["median_tps"] is None:
            continue
        by.setdefault(r["phase"] + ":" + str(r["wave"] // 100), []).append(r)
    ph = {}
    for r in R:
        if r["median_tps"] is None:
            continue
        k = r["phase"]
        ph.setdefault((k, (r["info"] or {}).get("evicted_mb") if r["info"] else None, 0), [])
    seq = []
    cur = None
    for r in R:
        if r["info"]:
            cur = {"phase": r["phase"], "H": r["info"].get("hog_target"), "ev": r["info"].get("evicted_mb"), "rows": []}
            seq.append(cur)
        if r["median_tps"] is not None and cur:
            cur["rows"].append(r)
    print(os.path.basename(d))
    for c in seq:
        rs = c["rows"]
        if not rs:
            continue
        print("  %-5s H=%-5s ev=%-6s n=%d  med/stream %.1f  agg(overlap) %.1f  sum %.1f  evicted_after=%s" % (
            c["phase"], c["H"], c["ev"], len(rs), st.median(x["median_tps"] for x in rs), st.median(x["agg_overlap_tps"] or 0 for x in rs),
            st.median(x["sum_tps"] for x in rs), [x["evicted_after"] for x in rs]))
