#!/bin/bash
# E3: prefill by passes + one decode round per pass (FLASH_PF_ROUND=1) against today. A/B on 4 slots with item arrivals.
#
# WHAT IT MEASURES (docs/PREFILL-SCHED.md 4): TTFT p50/p95 per request, TTCS p50/p95 per solved task, the inter-token
# gap of the decoding sequences (p50/p95 and the stall share), the server queue wait p95, tasks/hour, the prefill share
# of the request time, the passes per prompt and the row cap of a pass (engine log), and the cold-32K prefill time.
# DECIDES BY: cold 32K <= 2.5 s; ITL p95 <= 1.25x the off arm; tasks/hour not lower (its repeat spread is printed);
# the prefill share must fall. Full rule: docs/PREFILL-SCHED.md 4.
#
# USAGE
#   IMG=qengine:w64-pfround bench/w64/e3.sh            # 3 repeats, item arrivals
#   R=3 MODE=batch IMG=... bench/w64/e3.sh             # the E1 batch workload (100 tasks on 4 slots)
# OPEN LOOP (MODE=arrivals, the default): items of ITEM=4 tasks are released at a seeded exponential schedule (mean gap
# GAP seconds, TASKS in all); every task is one agentload process on one slot. The queue that forms is the SERVER's,
# not the harness's round-robin over 100 tasks enqueued at once (that alone puts the harness queue p50 at ~66-74 s on
# 4 slots and hides what the scheduler does). The same schedule (same SEED) is replayed in both arms.
# ORDER: R repeats, both arms in every repeat, the order inside a repeat randomized (seeded), so a drift of the machine
# hits both. The off arm is today's code in the same image; the on arm adds FLASH_PF_ROUND=1 and nothing else.
# COST: one boot per arm per repeat (~5 min: the model load), the fixtures, the 32K probe and the load window.
# EXIT: 0 = every criterion holds, 1 = a criterion fails, 2 = the run is not usable (an arm did not boot, the flag did
# not take effect, the greedy text differs between the arms = parity).
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-}; [ -n "$IMG" ] || IMG=qengine:w64-pfround
PORT=${PORT:-}; [ -n "$PORT" ] || PORT=18130
R=${R:-}; [ -n "$R" ] || R=3
MODE=${MODE:-}; [ -n "$MODE" ] || MODE=arrivals
TASKS=${TASKS:-}; [ -n "$TASKS" ] || TASKS=100
ITEM=${ITEM:-}; [ -n "$ITEM" ] || ITEM=4
GAP=${GAP:-}; [ -n "$GAP" ] || GAP=6.0
TURNS=${TURNS:-}; [ -n "$TURNS" ] || TURNS=3
SEED=${SEED:-}; [ -n "$SEED" ] || SEED=71
OUT=$REPO/bench/w64/results
mkdir -p $OUT
# the stand (PP2 23/17, 4 slots, MTP k=2): exactly E1's base flags
BASEFLAGS="--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5"
# the change under test (docs/PREFILL-SCHED.md 2): one engine pass per prefill call, FLASH_PF_ROUNDS decode rounds of
# every active sequence after it; nothing else differs
ONFLAGS="--env FLASH_PF_ROUND=1 --env FLASH_PF_ROUNDS=20"

die() { echo "E3: $*" >&2; exit 2; }
ipof() { docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "qe-w64-$1" 2>/dev/null; }
P() { printf '%s/e3_%s_%s' "$OUT" "$1" "$2"; }

# the embedded helper: order / drive / loop / global / cold32k / sample / share / merge / verdict
PYLIB=$(cat <<'PYEOF'
import json, math, os, random, subprocess, sys, time

def pct(v, q):
    if not v:
        return None
    s = sorted(v)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]

def mode_order(argv):
    r, seed = int(argv[0]), int(argv[1])
    rnd = random.Random(seed)
    for k in range(1, r + 1):
        pair = ["off", "on"]
        rnd.shuffle(pair)
        for arm in pair:
            print(arm, k)

def mode_drive(argv):
    a = dict(zip(argv[0::2], argv[1::2]))
    url, mode = a["--url"], a.get("--mode", "arrivals")
    tasks, item = int(a["--tasks"]), int(a.get("--item", 4))
    gap, turns = float(a.get("--gap", 6.0)), int(a.get("--turns", 3))
    seed, out, repo = int(a.get("--seed", 1)), a["--out"], a["--repo"]
    al = os.path.join(repo, "bench", "agentload.py")
    if mode == "batch":
        raw = out.replace(".json", "_raw.json")
        cmd = [sys.executable, al, "--url", url, "--slots", "4", "--tasks", str(tasks), "--turns", str(turns),
               "--max-tokens", "200", "--token-len", "6000", "--warm", "2", "--seeds", "11,12,13",
               "--temperature", "0", "--out", raw]
        subprocess.run(cmd, check=True)
        d = json.load(open(raw))
        res = {"mode": "batch", "offered_tasks": tasks, "tasks": d["counts"]["tasks"],  # (normalized, as arrivals)
               "solved": d["counts"]["solved"], "wall_s": d["run"]["wall_s"],
               "tasks_per_hour": d["rates"]["tasks_per_hour"],
               "ttft": d["ttft"], "ttcs": {"p50_s": d["latency"]["ttcs_p50_s"], "p95_s": d["latency"]["ttcs_p95_s"],
                                           "n": d["latency"]["n"]},
               "queue_delay": d["queue_delay"], "retries": d["counts"]["retries"],
               "timeouts": d["counts"]["timeouts"]}
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps(res), flush=True)
        return
    rnd = random.Random(seed)
    offsets, t = [], 0.0
    for k in range(0, tasks, item):
        t += rnd.expovariate(1.0 / gap)
        offsets.append(t)
    jobs, t0 = [], time.time()
    stem = os.path.basename(out).replace("_load.json", "")
    def launch(k):
        o = os.path.join(os.path.dirname(out), "p_%s_%03d.json" % (stem, k))
        cmd = [sys.executable, al, "--url", url, "--slots", "1", "--tasks", "1", "--turns", str(turns),
               "--max-tokens", "200", "--token-len", "6000", "--warm", "0", "--seeds", str(1000 + k),
               "--temperature", "0", "--out", o]
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT), o
    k = 0
    while k < tasks:
        wait = t0 + offsets[k // item] - time.time()
        if wait > 0:
            time.sleep(wait)
        for _ in range(min(item, tasks - k)):
            jobs.append(launch(k))
            k += 1
        while len([j for j in jobs if j[0].poll() is None]) > 16:
            time.sleep(0.2)
    recs, ttft, ttcs, qd = [], [], [], []
    for p, o in jobs:
        p.wait()
        if not os.path.exists(o):
            continue
        for r in json.load(open(o)).get("tasks") or []:
            recs.append(r)
            ttft += [x for x in (r.get("ttfts") or []) if x is not None]
            if r.get("ttcs_s") is not None and r.get("solved"):
                ttcs.append(r["ttcs_s"])
            if r.get("queue_delay_s") is not None:
                qd.append(r["queue_delay_s"])
    wall = time.time() - t0
    solved = sum(1 for r in recs if r.get("solved"))
    res = {"mode": "arrivals", "offered_tasks": tasks, "offered_per_hour": round(tasks / wall * 3600, 1) if wall else None,
           "wall_s": round(wall, 1), "tasks": len(recs), "solved": solved,
           "tasks_per_hour": round(solved / wall * 3600, 1) if wall else None,
           "ttft": {"p50_s": pct(ttft, 0.50), "p95_s": pct(ttft, 0.95), "n": len(ttft)},
           "ttcs": {"p50_s": pct(ttcs, 0.50), "p95_s": pct(ttcs, 0.95), "n": len(ttcs)},
           "queue_delay": {"p50_s": pct(qd, 0.50), "p95_s": pct(qd, 0.95)},
           "retries": sum(int(r.get("retries") or 0) for r in recs),
           "timeouts": sum(int(r.get("timeouts") or 0) for r in recs)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res), flush=True)

def load_jsonl(p):
    out = []
    for line in open(p, errors="replace"):
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out

def mode_sample(argv):
    # The inter-token gap of a decoding sequence, from a 20 Hz sample of /api/stats (a 50 ms quantum):
    #  - gaps: dt / tokens for every sample interval that advanced the sequence (the decode step, ~17 ms at 4 slots);
    #  - long_gap_share: the stall episodes (a run of >= 2 samples without a token: a prefill pass) per emitted token.
    #    That is the quantity the doc's p95 rule reduces to: one pass may be one gap in twenty (<= 0.05) of a
    #    sequence's gaps, else the p95 gap is the pass and not the step;
    #  - empty_share: diagnostics only (the fraction of intervals without a token; ~35 % even when the rule holds,
    #    because a 0.55 s pass covers 11 samples while the rounds after it cover 20).
    rows = load_jsonl(argv[0])
    prev, gaps, stalls, seen, wait, step, tps = {}, [], 0, 0, [], [], []
    runs, episodes, tokens = {}, {}, {}
    for r in rows:
        if "jobs" not in r:
            continue
        now = r["t"]
        if r.get("step_ms"):
            step.append(r["step_ms"])
        if r.get("tok_s_10") is not None:
            tps.append(r["tok_s_10"])
        cur = {}
        for j in r["jobs"]:
            sl = j.get("slot")
            if sl is None:
                continue
            cur[sl] = j
            if j.get("state") == "queued" and j.get("wait_s") is not None:
                wait.append(j["wait_s"])
        for sl, j in cur.items():
            if j.get("state") != "decode":
                continue
            p = prev.get(sl)
            if not p or p.get("state") != "decode":
                continue
            dt = now - p["t"]
            dg = (j.get("gen") or 0) - (p.get("gen") or 0)
            if dt <= 0 or dt > 2.0:
                continue
            seen += 1
            if dg <= 0:
                stalls += 1
                runs[sl] = runs.get(sl, 0) + 1
            else:
                gaps.append(dt / dg)
                if runs.get(sl, 0) >= 2:
                    episodes[sl] = episodes.get(sl, 0) + 1
                runs[sl] = 0
                tokens[sl] = tokens.get(sl, 0) + dg
        prev = dict((s, dict(j, t=now)) for s, j in cur.items())
    ep, tk = sum(episodes.values()), sum(tokens.values())
    res = {"samples": len(rows), "decode_intervals": seen,
           "long_gap_share": round(ep / tk, 4) if tk else None, "stall_episodes": ep, "tokens": tk,
           "empty_share": round(stalls / seen, 4) if seen else None,
           "itl_ms": {"p50": round(1000 * (pct(gaps, 0.50) or 0), 1), "p95": round(1000 * (pct(gaps, 0.95) or 0), 1),
                      "p99": round(1000 * (pct(gaps, 0.99) or 0), 1), "n": len(gaps)},
           "queue_wait_s": {"p50": pct(wait, 0.50), "p95": pct(wait, 0.95), "max": max(wait) if wait else None},
           "step_ms": {"p50": pct(step, 0.50), "p95": pct(step, 0.95)},
           "tok_s_10": {"p50": pct(tps, 0.50), "p95": pct(tps, 0.95)}}
    json.dump(res, open(argv[1], "w"), indent=1)
    print(json.dumps(res), flush=True)

def mode_share(argv):
    g0, g1 = json.load(open(argv[0])), json.load(open(argv[1]))
    log = open(argv[2], errors="replace").read()
    d = dict((k, (g1.get(k) or 0) - (g0.get(k) or 0)) for k in set(list(g0) + list(g1)))
    pf, dc = d.get("prefill_s") or 0, d.get("decode_s") or 0
    tot = pf + dc
    prompts, passes, rows, ms = 0, 0, {}, 0.0
    for line in log.splitlines():
        if "PP: slot" in line and "micro-batches of <=" in line:
            prompts += 1
            try:
                rowscap = line.split("micro-batches of <=")[1].split(" rows")[0].strip()
                n = line.split(":")[-1].split(" micro-batches")[0].split()[-1]
                passes += int(n)
                rows[rowscap] = rows.get(rowscap, 0) + 1
            except Exception:
                pass
        elif "PP: slot" in line and "through the pipeline in" in line:
            try:
                ms += float(line.rsplit(" in ", 1)[1].split(" ms")[0])
            except Exception:
                pass
    rounds = None
    for line in log.splitlines():
        if "decode rounds per pass" in line:
            try:
                rounds = int(line.split("FLASH_PF_ROUND: ")[1].split(" decode rounds")[0])
            except Exception:
                pass
    res = {"pf_round_taken": "FLASH_PF_ROUND: one prefill pass" in log, "rounds": rounds,
           "prefill_s": round(pf, 1), "decode_s": round(dc, 1),
           "prefill_share": round(pf / tot, 4) if tot else None,
           "prefill_tokens": d.get("prefill_tokens"), "gen_tokens": d.get("gen_tokens"),
           "requests": d.get("requests"), "prompts_through_pipeline": prompts, "passes": passes,
           "passes_per_prompt": round(passes / prompts, 2) if prompts else None,
           "pass_rows": rows, "pipeline_ms_sum": round(ms, 0),
           "prefill_rows_per_s": round((d.get("prefill_tokens") or 0) / pf, 1) if pf else None}
    json.dump(res, open(argv[3], "w"), indent=1)
    print(json.dumps(res), flush=True)

def mode_merge(argv):
    out, d = argv[-1], {}
    for p in argv[:-1]:
        b = os.path.basename(p)
        if "load" in b and b.endswith(".json"):
            d["load"] = json.load(open(p))
        elif b.endswith("_sample.json"):
            d["sample"] = json.load(open(p))
        elif "share" in b:
            d["share"] = json.load(open(p))
        elif "32k" in b:
            d["probe32k"] = open(p).read().strip()
    json.dump(d, open(out, "w"), indent=1)
    print(json.dumps(d)[:400])

def mode_verdict(argv):
    offs = [json.load(open(p)) for p in argv if os.path.basename(p).startswith("e3_off")]
    ons = [json.load(open(p)) for p in argv if os.path.basename(p).startswith("e3_on")]
    def med(xs, f):
        v = [f(x) for x in xs if f(x) is not None]
        return pct(v, 0.50) if v else None
    rows, ok = [], True
    def line(name, o, n, better):
        nonlocal ok
        if o is None or n is None:
            rows.append("%-26s off %10s   on %10s   FAIL (no data)" % (name, o, n))
            ok = False
            return
        good = (n >= o) if better == "up" else (n <= o)
        ok = ok and good
        rows.append("%-26s off %10.1f   on %10.1f   %s" % (name, o, n, "ok" if good else "FAIL"))
    # goodput: not lower than the off arm's own repeat spread (PLAN-STATUS rule 2: a difference below the spread is no
    # difference), and never below the off median by more than that spread
    off_th = [m["load"]["tasks_per_hour"] for m in offs if m["load"]["tasks_per_hour"]]
    on_th = [m["load"]["tasks_per_hour"] for m in ons if m["load"]["tasks_per_hour"]]
    th_ok = bool(off_th and on_th) and pct(on_th, 0.50) >= min(off_th) * 0.98
    rows_head = ["%-26s off %10.1f   on %10.1f   %s" % ("tasks/hour (spread)", pct(off_th, 0.50) or 0,
                                                       pct(on_th, 0.50) or 0, "ok" if th_ok else "FAIL")]
    rows.extend(rows_head)
    ok = ok and th_ok
    line("TTFT p95 ms", med(offs, lambda m: 1000 * m["load"]["ttft"]["p95_s"]), med(ons, lambda m: 1000 * m["load"]["ttft"]["p95_s"]), "dn")
    line("TTCS p95 ms", med(offs, lambda m: 1000 * m["load"]["ttcs"]["p95_s"]), med(ons, lambda m: 1000 * m["load"]["ttcs"]["p95_s"]), "dn")
    line("ITL p95 ms", med(offs, lambda m: m["sample"]["itl_ms"]["p95"]), med(ons, lambda m: m["sample"]["itl_ms"]["p95"]), "dn")
    rows.append("R (decode rounds/pass) on: %s   off: %s" % (
        [m["share"].get("rounds") for m in ons], [m["share"].get("rounds") for m in offs]))
    lg_off, lg_on = med(offs, lambda m: m["sample"]["long_gap_share"]), med(ons, lambda m: m["sample"]["long_gap_share"])
    lg_ok = lg_off is not None and lg_on is not None and lg_on <= lg_off
    ok = ok and lg_ok
    rows.append("%-26s off %10.3f   on %10.3f   %s" % ("long-gap share", lg_off or 0, lg_on or 0,
                                                       "ok" if lg_ok else "FAIL"))
    line("queue wait p95 s", med(offs, lambda m: m["sample"]["queue_wait_s"]["p95"]), med(ons, lambda m: m["sample"]["queue_wait_s"]["p95"]), "dn")
    line("prefill share", med(offs, lambda m: m["share"]["prefill_share"]), med(ons, lambda m: m["share"]["prefill_share"]), "dn")
    line("32K cold prefill s", med(offs, lambda m: float(m["probe32k"].split()[0])), med(ons, lambda m: float(m["probe32k"].split()[0])), "dn")
    k32 = med(ons, lambda m: float(m["probe32k"].split()[0]))
    itl_off, itl_on = med(offs, lambda m: m["sample"]["itl_ms"]["p95"]), med(ons, lambda m: m["sample"]["itl_ms"]["p95"])
    good32 = k32 is not None and k32 <= 2.5
    gooditl = itl_on is not None and itl_off is not None and itl_on <= 1.25 * itl_off
    ok = ok and good32 and gooditl
    rows.append("%-26s %s (32K %.2f s, cap 2.5 s)" % ("32K cap", "ok" if good32 else "FAIL", k32 or 0))
    rows.append("%-26s %s (ITL p95 %.1f vs %.1f ms)" % ("ITL cap 1.25x", "ok" if gooditl else "FAIL", itl_on or 0, itl_off or 0))
    lg = med(ons, lambda m: m["sample"]["long_gap_share"])
    goodlg = lg is not None and lg <= 0.05  # one pass = at most one gap in twenty (the doc's p95 rule)
    ok = ok and goodlg
    rows.append("%-26s %s (long-gap share %.3f, cap 0.05)" % ("one pass per 20 gaps", "ok" if goodlg else "FAIL", lg or 0))
    th = [m["load"]["tasks_per_hour"] for m in ons if m["load"]["tasks_per_hour"]]
    rows.append("tasks/hour on: %s" % (["%.0f" % x for x in th],))
    print("\n".join(rows))
    print("E3 VERDICT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

def _stats(url):
    import urllib.request
    return json.load(urllib.request.urlopen(url + "/api/stats", timeout=3))

def mode_loop(argv):
    url, dur = argv[0], float(argv[1])
    t0 = time.time()
    while time.time() - t0 < dur:
        try:
            d = _stats(url)
            g = d.get("global") or {}
            print(json.dumps({"t": time.time(),
                              "jobs": [{"slot": j.get("slot"), "state": j.get("state"), "gen": j.get("gen"),
                                        "wait_s": j.get("wait_s")} for j in d.get("jobs", [])],
                              "step_ms": (d.get("rate") or {}).get("step_ms"),
                              "tok_s_10": (d.get("rate") or {}).get("tok_s_10"),
                              "prefill_s": g.get("prefill_s"), "decode_s": g.get("decode_s"),
                              "prefill_tokens": g.get("prefill_tokens"), "gen_tokens": g.get("gen_tokens"),
                              "requests": g.get("requests")}), flush=True)
        except Exception as e:
            print(json.dumps({"t": time.time(), "err": str(e)[:100]}), flush=True)
        time.sleep(0.05)

def mode_global(argv):
    print(json.dumps(_stats(argv[0]).get("global") or {}))

def mode_cold32k(argv):
    import urllib.request
    fill = ("the quick brown fox jumps over the lazy dog. " * 4000)[:120000]
    prompt = "Read this log dump and answer with the single word DONE.\n" + fill + "\nAnswer:"
    body = json.dumps({"model": "qwen4-35b-a3b-qengine", "max_tokens": 4, "temperature": 0, "stream": True,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(argv[0] + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if line.startswith(b"data:"):
                print("%.3f" % (time.time() - t0))
                return
    print("0")

MODES = {"order": mode_order, "drive": mode_drive, "sample": mode_sample, "share": mode_share,
         "merge": mode_merge, "verdict": mode_verdict, "loop": mode_loop, "global": mode_global,
         "cold32k": mode_cold32k,
         "version": lambda a: print("e3lib 1")}
if __name__ == "__main__":
    MODES[sys.argv[1]](sys.argv[2:])
PYEOF
)
pyx() { python3 -c "$PYLIB" "$@"; }

# boot one arm: the container (ab.py, kept), its fixture suite for the parity check, and a check that the flag is in
boot() {  # name, on flags ("" for off)
  local nm=$1 onf=$2 cdir=/tmp/qe-corpus/e3-$1 buflog
  buflog=$(P $1 boot.log)
  rm -rf $cdir; mkdir -p $cdir
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  python3 $REPO/bench/w64/ab.py --name $nm --image "$IMG" --corpus $cdir --port $PORT --temperature 0 --keep \
      --scenarios edit,edit2,fresh,tool --conc 1,4 --reqs 1 --max-tokens 32 \
      --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0 --metrics-port 9393' $BASEFLAGS $onf \
      >"$buflog" 2>&1 || die "$nm: ab.py failed (see $buflog)"
  grep -q "wrote" "$buflog" || die "$nm: the server did not come up (see $buflog)"
  if [ -n "$onf" ]; then
    docker logs "qe-w64-$nm" 2>&1 | grep -q "FLASH_PF_ROUND: one prefill pass" ||
      die "$nm: no 'FLASH_PF_ROUND: one prefill pass' line in the server log: the image is not the patched one (IMG=$IMG)"
  fi
  [ -n "$(ipof $nm)" ] || die "$nm: no container IP (docker inspect)"
}

# one repeat of one arm
arm() {  # arm, repeat
  local arm=$1 rep=$2 nm onf= smp spid ip tag
  nm=$1_r$2
  echo "=== $nm $(date +%H:%M:%S)"
  [ "$arm" = on ] && onf="$ONFLAGS"
  boot $nm "$onf"
  ip=$(ipof $nm)
  pyx global "http://$ip:9393" >$(P $nm g0.json)
  pyx cold32k "http://127.0.0.1:$PORT" >$(P $nm 32k_idle.txt) || die "$nm: the cold-32K probe failed"
  smp=$(P $nm sample.jsonl)
  pyx loop "http://$ip:9393" 3600 >"$smp" 2>/dev/null &
  spid=$!
  pyx drive --url "http://127.0.0.1:$PORT" --mode "$MODE" --tasks $TASKS --item $ITEM --gap $GAP \
      --turns $TURNS --seed $SEED --out $(P $nm load.json) --repo $REPO \
      >$(P $nm load.log) 2>&1 || die "$nm: the load driver failed (see $(P $nm load.log))"
  pyx cold32k "http://127.0.0.1:$PORT" >$(P $nm 32k_load.txt) 2>/dev/null || true
  sleep 2
  kill $spid >/dev/null 2>&1
  wait $spid 2>/dev/null
  pyx global "http://$ip:9393" >$(P $nm g1.json)
  docker logs "qe-w64-$nm" >$(P $nm server.log) 2>&1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  pyx sample "$smp" $(P $nm sample.json) >/dev/null || die "$nm: the sampler output did not parse"
  pyx share $(P $nm g0.json) $(P $nm g1.json) $(P $nm server.log) $(P $nm share.json) >/dev/null
  pyx merge $(P $nm load.json) $(P $nm sample.json) $(P $nm share.json) $(P $nm 32k_idle.txt) $(P $nm merged.json) >/dev/null
  echo "--- $nm done"
  sleep 3
}

# the arms in the randomized interleaved order (the same seed replays the whole run)
while read -r arm_name rep; do
  arm "$arm_name" "$rep"
done < <(pyx order $R $SEED)

# parity of the greedy text (the fixtures ran in both arms of every repeat): a schedule may not change the words
PARITY=0
for rep in $(seq 1 $R); do
  if python3 $REPO/bench/w64/parity.py $OUT/e3_off_r$rep.json $OUT/e3_on_r$rep.json >$OUT/e3_parity_r$rep.txt 2>&1; then
    echo "parity r$rep: identical"
  else
    echo "parity r$rep: DIFFERENT (see $OUT/e3_parity_r$rep.txt)"
    PARITY=1
  fi
done

# the verdict: medians over the repeats, the caps of the doc, and the prefill share it has to move
MERGED=$(ls $OUT/e3_off_r*_merged.json $OUT/e3_on_r*_merged.json 2>/dev/null)
[ -n "$MERGED" ] || die "no merged summaries: nothing to decide"
pyx verdict $MERGED >$OUT/e3_verdict.txt
VRC=$?
cat $OUT/e3_verdict.txt
if [ $PARITY = 1 ]; then
  echo "E3: the greedy text differs between the arms: not a scheduling effect, do not ship it (parity)"
  exit 2
fi
[ $VRC = 0 ] && echo "E3_DONE_PASS" || echo "E3_DONE_FAIL"
exit $VRC
