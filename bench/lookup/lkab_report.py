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
            if last["n"] > 8 and last["gen"] >= 100:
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
ks = sorted(groups)
if len(ks) >= 2:
    a, b = ks[0], ks[1]
    common = set.intersection(*[set(p for nm in groups[k] for p in arms[nm]) for k in ks])
    ratios = []
    tps_r = []
    for p in common:
        def per(k):
            rs = [r for nm in groups[k] for r in arms[nm].get(p, [])]
            return (sum(r["acc"] + r["steps"] for r in rs) / sum(r["steps"] for r in rs), sum(r["gen"] for r in rs) / sum(r["gen"] / r["rate"] for r in rs))
        pa, pb = per(a), per(b)
        tps_r.append(pa[0] / pb[0]); ratios.append(pa[1] / pb[1])
    gm = lambda x: math.exp(sum(math.log(y) for y in x) / len(x))
    print("paired over %d prompts: %s/%s tok/step ratio gm=%.3f, decode tok/s ratio gm=%.3f median=%.3f" % (len(common), a, b, gm(tps_r), gm(ratios), statistics.median(ratios)))
