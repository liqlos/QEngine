#!/usr/bin/env python3
"""One A/B arm: boot a QEngine container with a given env, run the fixtures, save JSON.

usage: ab.py --name lk_on --image qengine:2.3.0-mig --env FLASH_PP_LOOKUP=1 ...
             [--scenarios edit,edit2,fresh,tool] [--conc 1,4] [--reqs 2] [--max-tokens 256]
             [--temperature 0] [--port 18070] [--out DIR] [--keep] [--corpus DIR]

Writes <out>/<name>.json: config, per-request records (ttft, gen_s, tokens, tok/s),
aggregates per (scenario, concurrency), server /api/stats deltas and the lkstats lines.
"""
import argparse, json, os, statistics, subprocess, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixtures  # noqa: E402

MODEL_DIR = "/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212"
CACHE = os.path.expanduser("~/Projects/homelab/ai/broker/var/qengine-cache")
MODELS = os.path.expanduser("~/Projects/homelab/ai/models")


def sh(cmd, check=False):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit("failed: %s\n%s\n%s" % (cmd, r.stdout, r.stderr))
    return r.stdout.strip()


def wait_ready(url, name, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = sh("docker inspect -f {{.State.Running}} %s" % name)
        if st != "true":
            return False, "container exited: " + sh("docker logs --tail 20 %s 2>&1" % name)
        try:
            r = requests.get(url + "/v1/models", timeout=5)
            if r.status_code == 200:
                return True, ""
        except Exception:
            pass
        time.sleep(5)
    return False, "timeout waiting for %s" % url


def one(url, model, prompt, max_tokens, temperature, thinking=False, lp=0):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if lp:
        body["logprobs"] = True
        body["top_logprobs"] = lp
    t0 = time.time()
    first = last = None
    lps = []
    usage = None
    text = []
    try:
        with requests.post(url + "/v1/chat/completions", json=body, stream=True, timeout=(10, 1200)) as r:
            if r.status_code != 200:
                return {"error": r.status_code, "body": r.text[:300]}
            for raw in r.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                d = raw[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                    last = time.time()
                if lp:
                    c0 = (j.get("choices") or [{}])[0]
                    for e in ((c0.get("logprobs") or {}).get("content") or []):
                        lps.append({"t": e.get("token"), "l": round(e.get("logprob") or 0.0, 4), "top": [(x.get("token"), round(x.get("logprob") or 0.0, 4)) for x in (e.get("top_logprobs") or [])]})
                ch = (j.get("choices") or [{}])[0].get("delta", {}).get("content")
                if ch:
                    if first is None:
                        first = time.time()
                    text.append(ch)  # (the whole reply: the parity runs compare it token for token)
    except Exception as e:
        return {"error": repr(e)}
    end = time.time()
    ttft = (first or end) - t0
    gen = (last or end) - (first or end)
    ctok = (usage or {}).get("completion_tokens") or 0
    ptok = (usage or {}).get("prompt_tokens") or 0
    return {"ttft_s": round(ttft, 3), "gen_s": round(gen, 3), "out_tokens": ctok,
            "prompt_tokens": ptok, "tok_s": round((ctok - 1) / gen, 2) if ctok > 1 and gen > 0 else None,
            "e2e_s": round(end - t0, 3), "sample": "".join(text)[:80].replace("\n", " "), "text": "".join(text), "lps": lps}


def run_group(url, model, scenario, conc, reqs, max_tokens, temperature, lp=0):
    from concurrent.futures import ThreadPoolExecutor
    p = fixtures.prompt(scenario)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        rs = list(ex.map(lambda _: one(url, model, p, max_tokens, temperature, False, lp), range(reqs)))
    wall = time.time() - t0
    ok = [r for r in rs if "tok_s" in r and r["tok_s"]]
    toks = sum(r.get("out_tokens") or 0 for r in ok)
    return {"scenario": scenario, "concurrency": conc, "requests": rs, "wall_s": round(wall, 2),
            "out_tokens": toks, "agg_tok_s": round(toks / wall, 1) if wall > 0 else None,
            "per_stream_tok_s": round(statistics.median([r["tok_s"] for r in ok]), 1) if ok else None,
            "ttft_p50_s": round(statistics.median([r["ttft_s"] for r in ok]), 3) if ok else None}


def stats(url):
    try:
        d = requests.get(url + "/api/stats", timeout=10).json()
    except Exception as e:
        return {"error": repr(e)}
    keep = {}
    for k in ("session", "rate", "runs", "parallel", "global", "graphs", "sched", "host_memory"):
        if k in d:
            keep[k] = d[k]
    if "parallel" in keep and isinstance(keep["parallel"], dict):
        keep["parallel"] = {k: v for k, v in keep["parallel"].items() if not isinstance(v, (list, dict))}
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--image", default="qengine:2.3.0-mig")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--mount", action="append", default=[], help="extra -v host:container[:ro] (e.g. drafter weights)")
    ap.add_argument("--args", default="--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0")
    ap.add_argument("--scenarios", default="edit,edit2,fresh,tool")
    ap.add_argument("--conc", default="1,4")
    ap.add_argument("--reqs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=18070)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--corpus", default="/tmp/qe-w64-corpus")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--warm", type=int, default=1, help="unmeasured warm-up requests per scenario")
    ap.add_argument("--logprobs", type=int, default=0, help="top_logprobs per position (parity diagnosis)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.corpus, exist_ok=True)
    name = "qe-w64-" + a.name
    url = "http://127.0.0.1:%d" % a.port
    sh("docker rm -f %s >/dev/null 2>&1" % name)
    envs = " ".join("-e %s" % e for e in a.env)
    extra = "".join("-v %s " % m for m in a.mount)
    cmd = (
        "docker run -d --name %s --gpus '\"device=%s\"' --ipc host --ulimit memlock=-1 "
        "--security-opt label=disable -p %d:8080 -v %s:/app/models:ro -v %s:/root/.cache/qengine "
        "-v %s:/corpus " + extra + "-e QE_MODEL=%s %s %s %s") % (
            name, a.gpus, a.port, MODELS, CACHE, a.corpus, MODEL_DIR, envs, a.image, a.args)
    print("start:", cmd, flush=True)
    sh(cmd, check=True)
    ok, why = wait_ready(url, name)
    rec = {"name": a.name, "image": a.image, "env": a.env, "args": a.args,
           "gpus": a.gpus, "ready": ok, "why": why, "stamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "model": "qwen4-35b-a3b-qengine", "groups": []}
    if not ok:
        print("NOT READY:", why[:2000], flush=True)
        json.dump(rec, open(os.path.join(a.out, a.name + ".json"), "w"), indent=1)
        sh("docker rm -f %s >/dev/null 2>&1" % name)
        return 1

    s0 = stats(url)
    lm0 = len(sh("docker logs %s 2>&1 | grep -c lkstats" % name))
    # warm-up: unmeasured, fills the slot history and the corpus ring
    for sc in a.scenarios.split(","):
        for _ in range(max(0, a.warm)):
            one(url, rec["model"], fixtures.prompt(sc), 64, a.temperature)
    for sc in a.scenarios.split(","):
        for w in fixtures.warm(sc):
            for _ in range(max(1, a.reqs)):
                one(url, rec["model"], fixtures.prompt(w), a.max_tokens, a.temperature)
    for sc in a.scenarios.split(","):
        for c in [int(x) for x in a.conc.split(",")]:
            g = run_group(url, rec["model"], sc, c, a.reqs, a.max_tokens, a.temperature, a.logprobs)
            print("%-6s c=%d agg=%s per_stream=%s ttft=%s" % (
                sc, c, g["agg_tok_s"], g["per_stream_tok_s"], g["ttft_p50_s"]), flush=True)
            rec["groups"].append(g)
    rec["stats0"] = s0
    rec["stats1"] = stats(url)
    rec["lkstats"] = sh("docker logs %s 2>&1 | grep lkstats | tail -6" % name).splitlines()
    rec["log_tail"] = sh("docker logs %s 2>&1 | tail -40" % name).splitlines()
    rec["log_head"] = sh("docker logs %s 2>&1 | head -40" % name).splitlines()
    json.dump(rec, open(os.path.join(a.out, a.name + ".json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, a.name + ".json"), flush=True)
    if not a.keep:
        sh("docker rm -f %s >/dev/null 2>&1" % name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
