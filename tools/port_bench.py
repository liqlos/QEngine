import json, os, shutil, subprocess, sys, threading, time, urllib.request, hashlib, statistics

D = os.environ.get("BENCH_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".bench"))
OUT = os.path.join(D, "out")
os.makedirs(OUT, exist_ok=True)
PORT = 18061
NAME = "qe-port-bench"
MODELS = "/home/aleksei/Projects/homelab/ai/models"
CACHE = "/home/aleksei/Projects/homelab/ai/broker/var/qengine-cache"
OLD = "qengine:2.0.0-vision-lk4"
NEW = "qengine:2.1.0-vision-lk1"
UP = "ghcr.io/bpx03/qengine:2.1.0"

BASE = {
    "QE_MODEL": "/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207",
    "FLASH_PAR": "pp", "FLASH_PP_LAYERS": "22,18", "FLASH_MAX_SEQS": "8", "FLASH_BATCH_K1_N": "0",
    "FLASH_MTP_K": "5", "FLASH_KV_ARCHIVE_GB": "1", "FLASH_PREFIX_GB": "0.5", "FLASH_EC_MARGIN_MB": "256,1280",
}
OURS = {
    "FLASH_PP_LOOKUP": "1", "FLASH_CORPUS": "33554432", "FLASH_CORPUS_MIN": "8", "FLASH_CORPUS_SCAN": "8388608",
    "QE_CORPUS_FILE": "/corpus/replies.txt",
}
CMD = ["--max-ctx", "1M", "--vision", "1", "--mtp-k", "2"]
CMD0 = ["--max-ctx", "1M", "--vision", "0", "--mtp-k", "2"]

TOPICS = ["the history of the printing press", "how a modern CPU pipeline works", "the water cycle on Earth",
          "the economics of container shipping", "the biology of honeybee colonies", "how compilers optimize loops",
          "the architecture of medieval cathedrals", "the physics of sailing"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def post(body, timeout=1800):
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(text, max_tokens, temp=0.0, ignore_eos=False, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    return post({"model": "x", "messages": msgs, "max_tokens": max_tokens,
                 "temperature": temp, "ignore_eos": ignore_eos, "chat_template_kwargs": {"enable_thinking": False}})


def start(image, env, tag, corpus, cmd):
    sh(["docker", "rm", "-f", NAME])
    args = ["docker", "run", "-d", "--name", NAME, "--gpus", "all", "--ipc", "host", "--ulimit", "memlock=-1:-1",
            "--security-opt", "label=disable", "-p", "%d:8080" % PORT,
            "-v", MODELS + ":/app/models:ro", "-v", CACHE + ":/root/.cache/qengine"]
    if corpus:
        cd = os.path.join(D, "corpus_run")
        shutil.rmtree(cd, ignore_errors=True)
        if corpus == "empty":
            os.makedirs(cd)
        else:
            shutil.copytree(os.path.join(D, "corpus0"), cd)
        args += ["-v", cd + ":/corpus"]
    for k, v in env.items():
        args += ["-e", "%s=%s" % (k, v)]
    args += [image] + cmd
    r = sh(args)
    if r.returncode:
        raise RuntimeError(r.stderr)
    t0 = time.time()
    while time.time() - t0 < 1500:
        st = sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME]).stdout.strip()
        if st != "true":
            raise RuntimeError("container exited: " + sh(["docker", "logs", "--tail", "40", NAME]).stderr[-3000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % PORT, timeout=5).read()
            chat("Say hi.", 8)
            log("ready", tag, "%.0fs" % (time.time() - t0))
            return time.time() - t0
        except Exception:
            time.sleep(5)
    raise RuntimeError("not ready in time")


def stop(tag):
    r = sh(["docker", "logs", NAME])
    with open(os.path.join(OUT, tag + ".log"), "w") as f:
        f.write(r.stdout + r.stderr)
    sh(["docker", "stop", "-t", "120", NAME])
    r = sh(["docker", "logs", NAME])
    with open(os.path.join(OUT, tag + ".log"), "w") as f:
        f.write(r.stdout + r.stderr)
    sh(["docker", "rm", "-f", NAME])


PROMPTS = ["Explain in detail how a hash map handles collisions, with a short Python example.",
           "Write a Python function that parses an ISO 8601 date string without external libraries, then explain it.",
           "List ten practical tips for writing maintainable C++ code, one paragraph each.",
           "Describe the TCP three-way handshake and what happens when a SYN is lost.",
           "Write a bash script that finds the five largest files under a directory and prints their sizes."]


def gate_a(tag, repeats):
    res = []
    for i, p in enumerate(PROMPTS):
        for r in range(repeats):
            o = chat(p, 256)
            c = o["choices"][0]["message"].get("content") or ""
            res.append({"i": i, "r": r, "md5": hashlib.md5(c.encode()).hexdigest(),
                        "n": o["usage"]["completion_tokens"], "text": c})
    json.dump(res, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    log(tag, [x["md5"][:8] for x in res])


def gate_b(tag):
    r = {}
    a = chat("Write a detailed technical overview of how B-trees work in databases, about 400 words.", 500)
    r["a"] = a["choices"][0]["message"]["content"]
    time.sleep(3)
    b = chat("Repeat the following text exactly, without any changes:\n\n" + r["a"], 600)
    r["b"] = b["choices"][0]["message"]["content"]
    time.sleep(3)
    c = chat("Give a detailed technical overview of how B-trees work in databases, roughly 400 words.", 500)
    r["c"] = c["choices"][0]["message"]["content"]
    r["b_same"] = r["b"].strip() == r["a"].strip()
    time.sleep(3)
    d = chat("Write a detailed technical overview of how B-trees work in databases, about 400 words.", 500,
             system="You are a helpful assistant.")
    r["d"] = d["choices"][0]["message"]["content"]
    time.sleep(3)
    json.dump(r, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    log(tag, "repeat exact", r["b_same"])


def gate_bb(tag):
    def par(fn, n=4):
        out = [None] * n
        th = [threading.Thread(target=lambda k=k: out.__setitem__(k, fn(k))) for k in range(n)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return out
    q = lambda k: "Write a detailed technical overview of %s, about 400 words." % TOPICS[k]
    a = par(lambda k: chat(q(k), 500)["choices"][0]["message"]["content"])
    time.sleep(3)
    b = par(lambda k: chat("Repeat the following text exactly, without any changes:\n\n" + a[k], 600)["choices"][0]["message"]["content"])
    time.sleep(3)
    d = par(lambda k: chat(q(k), 500, system="You are a helpful assistant.")["choices"][0]["message"]["content"])
    time.sleep(3)
    json.dump({"a": a, "b": b, "d": d}, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    log(tag, "repeat exact", [x.strip() == y.strip() for x, y in zip(a, b)], "sys same", [x == y for x, y in zip(a, d)])


def tput(tag, conc, ntok=600):
    out = [None] * conc
    wu = [threading.Thread(target=lambda k=k: chat("Count from %d upward in words, one number per line." % (k * 100), 80,
                                                   ignore_eos=True)) for k in range(conc)]
    for t in wu:
        t.start()
    for t in wu:
        t.join()
    time.sleep(2)

    def one(k):
        t = time.time()
        o = chat("Write a long, detailed essay about %s." % TOPICS[k % len(TOPICS)], ntok, temp=0.0, ignore_eos=True)
        out[k] = (o["usage"]["completion_tokens"], time.time() - t)

    th = [threading.Thread(target=one, args=(k,)) for k in range(conc)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    toks = sum(x[0] for x in out)
    v = toks / wall
    rec = {"tag": tag, "conc": conc, "tokens": toks, "wall": wall, "tok_s": v}
    with open(os.path.join(OUT, "tput.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    log(tag, "c%d" % conc, "%d tok %.1fs %.1f tok/s" % (toks, wall, v))
    return v


def run(image, env, tag, corpus, fn, cmd=CMD):
    try:
        start(image, env, tag, corpus, cmd)
        fn()
    except Exception as e:
        log("FAIL", tag, repr(e)[:2000])
    finally:
        stop(tag)


def main():
    which = sys.argv[1:] or ["c"]
    prod = dict(BASE, **OURS)
    lk = dict(prod, FLASH_LK_STATS="1", FLASH_LK_STATS_EVERY="8")
    CMD3 = ["--max-ctx", "1M", "--vision", "1", "--mtp-k", "3"]
    if "d" in which:
        run(OLD, lk, "bb_old", True, lambda: gate_bb("bb_old"))
        run(NEW, lk, "bb_new", True, lambda: gate_bb("bb_new"))
        for rep in range(3, 6):
            for img, nm in ((OLD, "old"), (NEW, "new")):
                tag = "w_%s_c4_r%d" % (nm, rep)
                run(img, prod, tag, True, lambda tag=tag: tput(tag, 4))
    if "c" in which:
        open(os.path.join(OUT, "tput.jsonl"), "a").write(json.dumps({"tag": "---- v2 warmup ----"}) + "\n")
        run(OLD, prod, "a_old_on", True, lambda: gate_a("a_old_on", 1), CMD0)
        run(OLD, lk, "b3_old_k2", True, lambda: gate_b("b3_old_k2"))
        run(NEW, lk, "b3_new_k2", True, lambda: gate_b("b3_new_k2"))
        run(OLD, lk, "b3_old_k3", True, lambda: gate_b("b3_old_k3"), CMD3)
        run(NEW, lk, "b3_new_k3", True, lambda: gate_b("b3_new_k3"), CMD3)
        for rep in range(3):
            for conc in (4, 8):
                for img, nm in ((OLD, "old"), (NEW, "new")):
                    tag = "w_%s_c%d_r%d" % (nm, conc, rep)
                    run(img, prod, tag, True, lambda tag=tag, conc=conc: tput(tag, conc))
        run(NEW, dict(prod, FLASH_PP_LOOKUP="0"), "w_newlkoff_c4", True, lambda: tput("w_newlkoff_c4", 4))
        run(NEW, prod, "w_newempty_c4", "empty", lambda: tput("w_newempty_c4", 4))
    rows = [json.loads(l) for l in open(os.path.join(OUT, "tput.jsonl")) if '"tok_s"' in l] if os.path.exists(os.path.join(OUT, "tput.jsonl")) else []
    for nm in ("old", "new"):
        for conc in (4, 8):
            v = [r["tok_s"] for r in rows if r["tag"].startswith("w_%s_c%d" % (nm, conc))]
            if v:
                log("MEDIAN", nm, "c%d" % conc, "%.1f" % statistics.median(v), [round(x, 1) for x in v])


if __name__ == "__main__":
    main()
