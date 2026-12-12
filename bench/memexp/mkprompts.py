import json, os, random, sys
src = json.load(open(os.path.expanduser("~/qe-bench/lookup-prompts.json")))
target = int(sys.argv[1]) if len(sys.argv) > 1 else 80000
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
out = sys.argv[3] if len(sys.argv) > 3 else "prompts.json"
rnd = random.Random(7)
idx = list(range(len(src)))
rnd.shuffle(idx)
res = []
pos = 0
for k in range(n):
    msgs = []
    tot = 0
    while tot < target and pos < len(idx):
        t = src[idx[pos]]
        pos += 1
        msgs.extend(t["messages"])
        tot += t["ctx"]
    res.append({"ctx": tot, "messages": msgs})
json.dump(res, open(out, "w"))
print([r["ctx"] for r in res], pos)
