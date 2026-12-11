import glob, math, os, re, statistics, sys

root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/qe-bench/lookup")
pat = sys.argv[2] if len(sys.argv) > 2 else "ab*"


def parse(path):
    out = {}
    last = None
    n = 0
    for l in open(path, errors="replace"):
        m = re.search(r"\[chat\] slot \d+ prompt (\d+) \(cached (\d+).*gen (\d+) @ ([\d.]+) tok/s", l)
        if m:
            n += 1
            p, c, g, r = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
            last = {"p": p, "gen": g, "rate": r, "n": n}
            continue
        m = re.search(r"SpecDecoding.*Accepted: (\d+) tokens.*MTP (\d+)/(\d+), lookup (\d+)/(\d+), (\d+) steps", l)
        if m and last:
            a, m1, m2, l1, l2, s = map(int, m.groups())
            last.update(acc=a, steps=s, la=l1, ld=l2)
            if last["n"] > 16 and last["gen"] >= 100:
                out.setdefault(last["p"], []).append(last)
            last = None
    return out


arms = {}
for d in sorted(glob.glob(root + "/" + pat)):
    name = os.path.basename(d)
    if os.path.exists(d + "/engine.log"):
        arms[name] = parse(d + "/engine.log")


def agg(names):
    A = S = 0
    G = T = 0.0
    for nm in names:
        for p, rs in arms[nm].items():
            for r in rs:
                A += r["acc"]; S += r["steps"]; G += r["gen"]; T += r["gen"] / r["rate"]
    return (A + S) / S if S else float("nan"), G / T if T else float("nan"), G


groups = {}
for nm in arms:
    key = re.sub(r"\d+$", "", nm)
    groups.setdefault(key, []).append(nm)
for k, v in groups.items():
    tps, rate, g = agg(v)
    print("%-10s n=%d requests=%d tokens=%d tok/step=%.3f decode tok/s=%.1f" % (k, len(v), sum(len(x) for nm in v for x in arms[nm].values()), g, tps, rate))
def lkstats(nms):
    rs = []
    ls = []
    for nm in nms:
        for l in open(os.path.join(root, nm, "engine.log"), errors="replace"):
            m = re.search(r"lookup_share=([\d.]+).*rows/step=([\d.]+)", l)
            if m:
                ls.append(float(m.group(1))); rs.append(float(m.group(2)))
    return (statistics.mean(rs), statistics.mean(ls), len(rs)) if rs else (float("nan"), float("nan"), 0)


gm = lambda x: math.exp(sum(math.log(y) for y in x) / len(x))
base = "abx" if "abx" in groups else sorted(groups)[0]
for k in sorted(groups):
    rows, share, nl = lkstats(groups[k])
    print("%-10s lkstats rows/step=%.2f lookup_share=%.3f (%d lines)" % (k, rows, share, nl))
    if k == base:
        continue
    common = set(p for nm in groups[k] for p in arms[nm]) & set(p for nm in groups[base] for p in arms[nm])
    tr, rr = [], []
    for p in common:
        def per(g):
            xs = [x for nm in groups[g] for x in arms[nm].get(p, [])]
            return (sum(x["acc"] + x["steps"] for x in xs) / sum(x["steps"] for x in xs), sum(x["gen"] for x in xs) / sum(x["gen"] / x["rate"] for x in xs))
        a, b = per(k), per(base)
        tr.append(a[0] / b[0]); rr.append(a[1] / b[1])
    if common:
        print("  vs %s over %d prompts: tok/step x%.3f, decode tok/s x%.3f (median x%.3f)" % (base, len(common), gm(tr), gm(rr), statistics.median(rr)))
