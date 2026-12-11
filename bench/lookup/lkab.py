import argparse, json, statistics, threading, time
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:18095")
ap.add_argument("--prompts", required=True)
ap.add_argument("--conc", type=int, default=8)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=500)
ap.add_argument("--warm-tokens", type=int, default=150)
ap.add_argument("--temperature", type=float, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
P = json.load(open(a.prompts))


def one(msgs, mt, res, i):
    body = {"model": "local", "messages": msgs, "max_tokens": mt, "stream": True,
            "stream_options": {"include_usage": True}}
    if a.temperature is not None:
        body["temperature"] = a.temperature
    t0 = time.time()
    first = last = None
    n = 0
    usage = {}
    try:
        r = requests.post(a.base + "/v1/chat/completions", json=body, stream=True, timeout=(30, 3600))
        if r.status_code != 200:
            res[i] = {"error": "HTTP %d %s" % (r.status_code, r.text[:300])}
            return
        raws = []
        for raw in r.iter_lines(decode_unicode=True):
            if len(raws) < 3:
                raws.append(raw[:300])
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
    res[i] = {"raw": raws if n == 0 else None, "t0": t0, "first": first, "last": last, "chunks": n,
              "completion": int(usage.get("completion_tokens") or 0), "prompt": int(usage.get("prompt_tokens") or 0),
              "cached": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}


def primed(p):
    m = [dict(x) for x in p["messages"]]
    m[-1]["content"] = m[-1]["content"] + " "
    return {"messages": m}


def wave(prompts, mt):
    pres = [None] * len(prompts)
    th = [threading.Thread(target=one, args=(primed(p)["messages"], 1, pres, i)) for i, p in enumerate(prompts)]
    [t.start() for t in th]
    [t.join() for t in th]
    res = [None] * len(prompts)
    th = [threading.Thread(target=one, args=(p["messages"], mt, res, i)) for i, p in enumerate(prompts)]
    t0 = time.time()
    [t.start() for t in th]
    [t.join() for t in th]
    return res, t0, time.time()


rows = []
res, t0, t1 = wave(P[:a.conc], a.warm_tokens)
rows.append({"round": 0, "t0": t0, "t1": t1, "streams": res})
for r in range(1, a.rounds + 1):
    pr = P[r * a.conc:(r + 1) * a.conc]
    res, t0, t1 = wave(pr, a.max_tokens)
    for x in res:
        if x and not x.get("completion"):
            x["completion"] = x.get("chunks", 0)
    print(json.dumps(res[:2])[:600], flush=True)
    ok = [x for x in res if x and "error" not in x and x["first"] and x["completion"] > 8]
    if not ok:
        continue
    rates = [(x["completion"] - 1) / (x["last"] - x["first"]) for x in ok if x["last"] > x["first"]]
    dec0 = max(x["first"] for x in ok)
    dec1 = min(x["last"] for x in ok)
    ov_tokens = sum(x["completion"] * max(0.0, (min(x["last"], dec1) - max(x["first"], dec0))) / (x["last"] - x["first"]) for x in ok if x["last"] > x["first"])
    row = {"round": r, "t0": t0, "t1": t1, "streams": res, "ok": len(ok), "median_stream_tok_s": statistics.median(rates) if rates else None,
           "sum_stream_tok_s": sum(rates), "overlap_s": dec1 - dec0, "overlap_agg_tok_s": ov_tokens / (dec1 - dec0) if dec1 > dec0 else None,
           "tokens": sum(x["completion"] for x in ok), "wall_s": t1 - t0}
    rows.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "streams"}), flush=True)
json.dump(rows, open(a.out, "w"))
