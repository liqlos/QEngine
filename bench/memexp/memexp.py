import os, argparse, json, re, statistics, subprocess, threading, time
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:18160")
ap.add_argument("--prompts", required=True)
ap.add_argument("--conc", type=int, default=5)
ap.add_argument("--max-tokens", type=int, default=1200)
ap.add_argument("--hog", default="")
ap.add_argument("--card", type=int, default=0)
ap.add_argument("--container", default="")
ap.add_argument("--plan", default="base:4,hog:4,base:4")
ap.add_argument("--evict-mb", type=int, default=0)
ap.add_argument("--burn", type=int, default=0)
ap.add_argument("--hog-extra-mb", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="t")
ap.add_argument("--stats", default="")
ap.add_argument("--idle-s", type=float, default=20.0)
ap.add_argument("--sample-s", type=float, default=2.0)
a = ap.parse_args()
P = json.load(open(a.prompts))[: a.conc]
TAILS = [
    "Before choosing the next action, think through the design in detail: list the invariants, the failure modes and how each could be verified. Then state the next step.",
    "Reason carefully about whether the last tool result changes your plan. Enumerate alternatives, weigh them, and then decide the next step.",
    "Think aloud about the root cause of the problem so far, check your assumptions against the output above, and then proceed.",
    "Walk through the code paths that matter here step by step, and decide what to inspect or change next.",
    "Review everything above for mistakes, summarise what is known and unknown, and then pick the next command.",
    "Plan the remaining work as a numbered list with reasons, then execute the first item.",
]


def one(msgs, mt, res, i):
    body = {"model": "local", "messages": msgs, "max_tokens": mt, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = last = None
    n = 0
    usage = {}
    try:
        r = requests.post(a.base + "/v1/chat/completions", json=body, stream=True, timeout=(30, 3600), headers={"X-QE-Session": "mx-%s-%d" % (a.tag, i)})
        if r.status_code != 200:
            res[i] = {"error": "HTTP %d %s" % (r.status_code, r.text[:200])}
            return
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            d = raw[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    now = time.time()
                    first = first or now
                    last = now
                    n += 1
    except Exception as ex:
        res[i] = {"error": repr(ex)[:200]}
        return
    res[i] = {"t0": t0, "first": first, "last": last, "chunks": n,
              "completion": int(usage.get("completion_tokens") or 0), "prompt": int(usage.get("prompt_tokens") or 0),
              "cached": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}


def msgs_for(p, w):
    m = [dict(x) for x in p["messages"]]
    m[-1]["content"] = (m[-1]["content"] if isinstance(m[-1]["content"], str) else "") + "\n\n" + TAILS[w % len(TAILS)] + " (round %d)" % w
    return m


def run_wave(w, mt):
    res = [None] * len(P)
    th = [threading.Thread(target=one, args=(msgs_for(p, w), mt, res, i)) for i, p in enumerate(P)]
    t0 = time.time()
    [t.start() for t in th]
    [t.join() for t in th]
    return res, t0, time.time()


def prime():
    res = [None] * len(P)
    th = [threading.Thread(target=one, args=(msgs_for(p, 0), 1, res, i)) for i, p in enumerate(P)]
    t0 = time.time()
    [t.start() for t in th]
    [t.join() for t in th]
    return time.time() - t0


def snap():
    if not a.stats:
        return None
    try:
        j = requests.get(a.stats, timeout=5).json()
        return (j.get("parallel") or {}).get("vram")
    except Exception:
        return None


def host_backed():
    v = snap()
    if v:
        return int(round(v[a.card]["host_backed_mb"] + v[a.card]["fx_given_back_mb"]))
    if not a.container:
        return None
    out = subprocess.run(["docker", "logs", "--tail", "4000", a.container], capture_output=True, text=True)
    txt = out.stdout + out.stderr
    last = None
    for mm in re.finditer(r"GPU0 VRAM (?:pressure \(.*?\)|free again): .*?\((\d+) MB (?:host-backed now|still host-backed)", txt):
        last = int(mm.group(1))
    return last if last is not None else 0


samples = []


def sampler(stop):
    while not stop.is_set():
        v = snap()
        if v:
            samples.append((time.time(), v))
        stop.wait(a.sample_s)


def hog_cmd(cmd):
    if hogp:
        hogp.stdin.write(cmd + "\n")
        hogp.stdin.flush()
        return hogp.stdout.readline().strip()


hogp = None
if a.hog:
    hogp = subprocess.Popen([a.hog, str(a.card)], env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    hogp.stdout.readline()
    hog_cmd("mem 0")
rows = []
log = {"prime_s": prime()}
print("prime", log["prime_s"], flush=True)


for w in range(2):
    run_wave(100 + w, 300)
wave_i = 0
for ph in a.plan.split(","):
    kind, cnt = ph.split(":")
    hogmb = a.hog_extra_mb + a.evict_mb
    if "@" in kind:
        kind, hm = kind.split("@")
        hogmb = int(hm)
    info = {"kind": kind, "hog_target": hogmb}
    if kind == "hog":
        hog_cmd("mem %d" % hogmb)
        if a.burn:
            hog_cmd("burn %d" % a.burn)
        time.sleep(3)
        run_wave(200 + wave_i, 600)
        info.update(hog_have=hog_cmd("stat"), evicted_mb=host_backed())
    elif kind == "burn":
        hog_cmd("burn %d" % a.burn)
        time.sleep(3)
        run_wave(400 + wave_i, 600)
    elif kind in ("idle", "ihog"):
        tl = []
        t0i = time.time()
        hog_cmd("burn 0")
        hog_cmd("mem %d" % (hogmb if kind == "ihog" else 0))
        while time.time() - t0i < a.idle_s:
            v = snap()
            hv = hog_cmd("stat")
            if v:
                c = v[a.card]
                tl.append([round(time.time() - t0i, 2), int(c["host_backed_mb"] + c["fx_given_back_mb"]), int(c["free_mb"]),
                           int(hv.split()[-1]) if hv else None, c.get("moves_back"), c.get("moved_back_mb")])
            time.sleep(0.5)
        info.update(idle_timeline=tl, hog_have=hog_cmd("stat"), evicted_mb=host_backed())
        print(json.dumps({"idle_phase": kind, "target": hogmb, "timeline": tl}), flush=True)
    elif kind == "base":
        hog_cmd("burn 0")
        hog_cmd("mem 0")
        time.sleep(3)
        run_wave(300 + wave_i, 600)
        info["evicted_mb"] = host_backed()
    for k in range(int(cnt)):
        hb0 = host_backed()
        v0 = snap()
        stop = threading.Event()
        samples.clear()
        th_s = threading.Thread(target=sampler, args=(stop,))
        th_s.start()
        res, t0, t1 = run_wave(wave_i, a.max_tokens)
        stop.set()
        th_s.join()
        tl_w = [[round(s0 - t0, 2), int(s1[a.card]["host_backed_mb"] + s1[a.card]["fx_given_back_mb"]), int(s1[a.card]["free_mb"])] for s0, s1 in samples]
        v1 = snap()
        hb1 = host_backed()
        wave_i += 1
        ok = [x for x in res if x and "error" not in x and x["first"] and x["completion"] > 50]
        rates = [(x["completion"] - 1) / (x["last"] - x["first"]) for x in ok if x["last"] > x["first"]]
        dec0 = max(x["first"] for x in ok) if ok else 0
        dec1 = min(x["last"] for x in ok) if ok else 0
        ov = 0.0
        for x in ok:
            if x["last"] > x["first"]:
                ov += x["completion"] * max(0.0, min(x["last"], dec1) - max(x["first"], dec0)) / (x["last"] - x["first"])
        row = {"phase": kind, "wave": wave_i, "ok": len(ok), "median_tps": statistics.median(rates) if rates else None,
               "sum_tps": sum(rates), "agg_overlap_tps": ov / (dec1 - dec0) if dec1 > dec0 else None,
               "overlap_s": dec1 - dec0, "ttft_med_s": statistics.median([x["first"] - x["t0"] for x in ok]) if ok else None, "ttft_max_s": max([x["first"] - x["t0"] for x in ok] or [None]), "tokens": sum(x["completion"] for x in ok), "wall_s": t1 - t0,
               "evicted_before": hb0, "evicted_after": hb1, "info": info if k == 0 else None,
               "vram0": v0, "vram1": v1, "vram_min_free_mb": min([s[1][a.card]["free_mb"] for s in samples] or [None]), "vram_max_hb_mb": max([s[1][a.card]["host_backed_mb"] + s[1][a.card]["fx_given_back_mb"] for s in samples] or [None]), "errors": [x for x in res if x and "error" in x], "timeline": tl_w, "hog_have_after": hog_cmd("stat"), "prompt": [x.get("prompt") for x in res if x], "cached": [x.get("cached") for x in res if x]}
        rows.append(row)
        print(json.dumps({k2: v for k2, v in row.items() if k2 not in ("prompt", "cached", "vram0", "vram1", "timeline")}), flush=True)
if hogp:
    hog_cmd("quit")
json.dump({"meta": log, "rows": rows}, open(a.out, "w"))
