#!/bin/bash
# SCHED-QUEUE gate (docs/SCHED-QUEUE.md section 5): 8 seats, --conv concurrent conversations, paced arrivals.
# Arms: off / park (FLASH_SLOT_PARK) / edf (FLASH_ADM_EDF) / both, R repeats; each repeat has its own off run,
# which is also its --ar-baseline. Every arm also runs the 4 greedy fixtures through ab.py for parity.py (4/4).
#
# queue p95 is start_lag p95 (task start minus its scheduled arrival, agentload tasks[].start_lag_s): the
# queue_delay.p95_s of the JSON is measured from run start and at 60 tasks / 0.5 task/s is the arrival schedule
# itself (docs/SCHED-QUEUE.md section 1.3), not queueing. gate_report() prints the table, one line per
# criterion and GATE: PASS/FAIL; the script exits 0 only when every arm passes every criterion, 1 when a
# criterion fails, 2 when the run is unusable (an arm failed to boot, parity broke, the baseline does not
# match the arm, or an arm has fewer than R repeats). "paced8.sh --table-only [DIR]" runs that same gate on
# existing results without starting anything (R=.. sets how many repeats the gate requires).
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-cur}
R=${R:-3}
SEATS=${SEATS:-8}          # engine seats (FLASH_MAX_SEQS)
CONV=${CONV:-8}            # concurrent conversations; must be > SEATS for a server-side queue (section 4)
RATE=${RATE:-0.5}          # task/s: the literal W64 8.3 load; the gate arm uses CONV=16 RATE=1.5
TOOL=${TOOL:-5}            # tool pause between turns (s); > FLASH_PARK_MS so park can act
TASKS=${TASKS:-60}
OUT=${OUT:-/tmp/paced8}
PORT=${PORT:-18130}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=$SEATS --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
P=(--env FLASH_SLOT_PARK=1 --env FLASH_PARK_MS=3000 --env FLASH_PARK_MIN_TOKENS=1024)
E=(--env FLASH_ADM_EDF=1 --env FLASH_ADM_SLO_MS=5000)

# one arm: start the engine with the arm env, run the 4 parity fixtures, then the paced load
run_arm() {
  local nm=$1; shift; local extra=("$@")
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S) env: ${extra[*]:-none}"
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port $PORT --temperature 0 \
    --scenarios edit,edit2,fresh,tool --conc 1 --reqs 1 --max-tokens 8 --warm 1 --keep \
    --out $OUT/ab --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${extra[@]}" >/dev/null 2>&1
  sleep 4
  local base=()
  if [ "${nm%%-*}" != off ]; then base=(--ar-baseline $OUT/off-${REP}.json); fi
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:$PORT --slots $CONV --tasks $TASKS --turns 3 \
    --max-tokens 200 --token-len 6000 --tool-wait $TOOL --warm 2 --seeds $REP --arrivals drain \
    --arrival-rate $RATE --out $OUT/$nm.json "${base[@]}" 2>&1 \
    | grep -aE "tasks/hour|TTFT p50|TTCS p95|queue p95|fairness: (service p95|vs baseline)" || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
}

# gate/table: read the results, run parity.py per arm and repeat, print the table and one line per
# criterion, then GATE: PASS/FAIL; exits 0 (all pass), 1 (a criterion fails), 2 (run unusable).
gate_report() {
  python3 - "$OUT" "$R" "$CONV" "$RATE" "$SEATS" "$REPO" <<"PYEOF"
import glob, json, os, statistics as st, subprocess, sys

out, reps = sys.argv[1], int(sys.argv[2])
conv, rate, seats, repo = int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
reps = max(1, reps)
parity_py = os.path.join(repo, "bench", "w64", "parity.py")
ARMS = ("off", "park", "edf", "both")
GATE_ARMS = ("park", "edf", "both")
FIXTURES = ("edit", "edit2", "fresh", "tool")
NFIX = len(FIXTURES)
LAG_MAX = 0.70
TPH_MIN = 0.98
TTCS_MAX = 1.00
SR_SLACK = 0.03
TOOL_DEFAULT = 1.0
TURNS_DEFAULT = 3
PAIR_KEYS = ("seeds", "tasks", "mix", "turns", "tool_wait", "arrivals", "arrival_rate",
             "slots", "token_len", "max_tokens", "temperature", "retries", "thinking")


def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def p95(values):
    values = sorted(values)
    return values[min(len(values) - 1, int(0.95 * len(values)))] if values else None


def mean(values):
    values = [v for v in values if v is not None]
    return st.mean(values) if values else None


def fs(value, spec):
    return "-" if value is None else spec % value


def fx(value, spec="%.3fx"):
    return "-" if value is None else spec % value


def ms(value):
    return None if value is None else 1000 * value


def ratio(a, b):
    return None if a is None or b in (None, 0) else a / b


def vd(flag):
    return "PASS" if flag else "FAIL"


def lag_p95(doc):
    """(raw p95, net p95, W): net removes the fixed tool-wait, k * W per slot position k."""
    cfg = doc.get("config") or {}
    slots = max(1, int(cfg.get("slots") or conv))
    tool_wait = cfg.get("tool_wait")
    tool_wait = TOOL_DEFAULT if tool_wait is None else float(tool_wait)
    turns = int(cfg.get("turns") or TURNS_DEFAULT)
    wait = tool_wait * max(0, turns - 1)
    by_slot = {}
    for rec in doc.get("tasks") or []:
        if rec.get("start_lag_s") is None:
            continue
        slot = rec.get("slot")
        slot = int(rec.get("index") or 0) % slots if slot is None else int(slot) % slots
        by_slot.setdefault(slot, []).append(rec)
    raw, net = [], []
    for key in sorted(by_slot):
        rows = sorted(by_slot[key], key=lambda rec: int(rec.get("index") or 0))
        for k, rec in enumerate(rows):
            raw.append(float(rec["start_lag_s"]))
            net.append(float(rec["start_lag_s"]) - k * wait)
    return p95(raw), p95(net), wait


def metrics(doc):
    lat = doc.get("latency") or {}
    ttft = doc.get("ttft") or {}
    rates = doc.get("rates") or {}
    counts = doc.get("counts") or {}
    tasks = counts.get("tasks")
    solved = counts.get("solved")
    success = rates.get("success_rate")
    if success is None and tasks:
        success = float(solved or 0) / float(tasks)
    raw95, net95, wait = lag_p95(doc)
    return {"tph": rates.get("tasks_per_hour"), "sr": success,
            "solved": solved, "tasks": tasks,
            "ttft50": ttft.get("p50_s"), "ttft95": ttft.get("p95_s"),
            "ttcs50": lat.get("ttcs_p50_s"), "ttcs95": lat.get("ttcs_p95_s"),
            "lag_raw95": raw95, "lag_net95": net95, "wait": wait,
            "runrel95": (doc.get("queue_delay") or {}).get("p95_s"),
            "inflight": (doc.get("paced") or {}).get("mean_in_flight"),
            "share": ((doc.get("fairness") or {}).get("baseline") or {}).get("share_above"),
            "n": len(doc.get("tasks") or [])}


def pairing_problem(base, cand):
    """Why the arm may not be compared with this baseline (empty list = same seeds/tasks/mix/load)."""
    bad = []
    cb, cc = base.get("config") or {}, cand.get("config") or {}
    for key in PAIR_KEYS:
        if cb.get(key) != cc.get(key):
            bad.append("%s %r vs %r" % (key, cb.get(key), cc.get(key)))
    fb = (cand.get("fairness") or {}).get("baseline")
    if not fb:
        bad.append("fairness.baseline is null (arm ran without --ar-baseline)")
    else:
        for key, value in (fb.get("config") or {}).items():
            if cb.get(key) != value:
                bad.append("baseline snapshot %s %r vs %r" % (key, value, cb.get(key)))
    return bad


def fixture_problem(path):
    doc = load(path)
    if doc is None:
        return "unreadable fixture %s" % os.path.basename(path)
    if not doc.get("ready"):
        return "engine not ready (%s)" % " ".join(str(doc.get("why") or "").split())[:160]
    groups = doc.get("groups") or []
    reqs = [rec for grp in groups for rec in (grp.get("requests") or [])]
    if len(groups) != NFIX or len(reqs) != NFIX:
        return "expected %d fixtures/requests, got %d/%d" % (NFIX, len(groups), len(reqs))
    names = sorted(str(grp.get("scenario")) for grp in groups)
    if names != sorted(FIXTURES):
        return "fixtures %s, expected %s" % (",".join(names), ",".join(FIXTURES))
    empty = ["%s#%d" % (grp.get("scenario"), i) for grp in groups
             for i, rec in enumerate(grp.get("requests") or []) if not str(rec.get("text") or "").strip()]
    if empty:
        return "empty reply in %s (parity.py would call empty == empty identical)" % ",".join(empty)
    return None


def parity_check(rep, arm):
    base = os.path.join(out, "ab", "off-%d.json" % rep)
    cand = os.path.join(out, "ab", "%s-%d.json" % (arm, rep))
    for path in (base, cand):
        if not os.path.exists(path):
            return "FAIL", 0, 0, "fixture %s missing" % os.path.basename(path)
    problem = fixture_problem(base) or fixture_problem(cand)
    if problem:
        return "FAIL", 0, 0, problem
    try:
        run = subprocess.run([sys.executable, parity_py, base, cand],
                             capture_output=True, text=True, timeout=300)
    except Exception as exc:
        return "FAIL", 0, 0, "parity.py did not run: %r" % (exc,)
    msg = (run.stdout or "") + (run.stderr or "")
    identical = total = 0
    for line in msg.splitlines():
        if " identical, " in line and line.rstrip().endswith("requests"):
            tail = line.rsplit(":", 1)[-1].strip()
            try:
                identical = int(tail.split()[0])
                total = int(tail.split("of")[-1].split()[0])
            except Exception:
                pass
    if run.returncode == 0 and identical == total == NFIX:
        return "PASS", identical, total, ""
    lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
    first = next((ln for ln in lines if ln.startswith("DIFF")), lines[0] if lines else "parity.py rc=%d" % run.returncode)
    return "FAIL", identical, total, first[:200]


def main():
    data, missing, bad_load = {}, [], []
    for rep in range(1, reps + 1):
        for arm in ARMS:
            path = os.path.join(out, "%s-%d.json" % (arm, rep))
            doc = load(path) if os.path.exists(path) else None
            if doc is None:
                missing.append("%s-%d" % (arm, rep))
                continue
            m = metrics(doc)
            ok = (bool(m["n"]) and m["tph"] is not None and m["sr"] is not None
                  and m["lag_raw95"] is not None and m["lag_net95"] is not None
                  and m["ttcs95"] is not None)
            data[(arm, rep)] = {"m": m, "doc": doc, "ok": ok}
            if not ok:
                bad_load.append("%s-%d has no usable load result" % (arm, rep))

    print("=== PARITY (4 greedy fixtures per arm and repeat, the arm vs off of the same repeat)")
    parity = {}
    for rep in range(1, reps + 1):
        for arm in GATE_ARMS:
            status, same, total, why = parity_check(rep, arm)
            parity[(arm, rep)] = status
            if status == "PASS":
                print("parity %s-%d: PASS (%d/%d)" % (arm, rep, same, total))
            else:
                print("parity %s-%d: FAIL (%s)" % (arm, rep, why))

    print("")
    wait_show = next((entry["m"]["wait"] for entry in data.values() if entry["ok"]),
                     TOOL_DEFAULT * (TURNS_DEFAULT - 1))
    print("=== TABLE (mean of repeats 1..%d; lag p95 = arrival-relative start_lag p95 over tasks[])" % reps)
    print("    net p95 removes the fixed tool-wait: start_lag - k*W, W = tool_wait*(turns-1) = %.1f s, k = slot position" % wait_show)
    extra = []
    for arm in ARMS:
        for path in glob.glob(os.path.join(out, "%s-*.json" % arm)):
            stem = os.path.basename(path)[len(arm) + 1:-5]
            if stem.isdigit() and int(stem) > reps:
                extra.append(os.path.basename(path))
    if extra:
        print("    note: ignoring results for repeats > R=%d: %s" % (reps, ", ".join(sorted(extra))))
    print("%-5s %2s  %8s  %12s  %12s  %9s  %9s  %7s  %6s  %s" % (
        "arm", "n", "tasks/h", "TTFT p50/p95", "TTCS p50/p95", "lag p95 s", "net p95 s", "runrel s", "inflt", "slow-vs-off"))
    for arm in ARMS:
        vals = [data[(arm, rep)]["m"] for rep in range(1, reps + 1) if (arm, rep) in data and data[(arm, rep)]["ok"]]
        if not vals:
            print("%-5s %2d  %8s  %12s  %12s  %9s  %9s  %7s  %6s  %s" % (
                arm, 0, "-", "-", "-", "-", "-", "-", "-", "-"))
            continue
        share = mean([v["share"] for v in vals])
        print("%-5s %2d  %8s  %6s/%5s  %6s/%5s  %9s  %9s  %7s  %6s  %s" % (
            arm, len(vals),
            fs(mean([v["tph"] for v in vals]), "%8.1f"),
            fs(ms(mean([v["ttft50"] for v in vals])), "%6.0f"),
            fs(ms(mean([v["ttft95"] for v in vals])), "%5.0f"),
            fs(mean([v["ttcs50"] for v in vals]), "%6.2f"),
            fs(mean([v["ttcs95"] for v in vals]), "%5.2f"),
            fs(mean([v["lag_raw95"] for v in vals]), "%9.1f"),
            fs(mean([v["lag_net95"] for v in vals]), "%9.1f"),
            fs(mean([v["runrel95"] for v in vals]), "%7.1f"),
            fs(mean([v["inflight"] for v in vals]), "%6.1f"),
            "-" if share is None else "%.0f%%" % (100 * share)))
    probe = None
    if ("off", 1) in data and data[("off", 1)]["ok"]:
        probe = data[("off", 1)]["doc"]
    else:
        probe = next((entry["doc"] for entry in data.values() if entry["ok"]), None)
    conv_show, rate_show = conv, rate
    if probe is not None:
        cfg = probe.get("config") or {}
        conv_show = int(cfg.get("slots") or conv)
        rate_show = float(cfg.get("arrival_rate") or rate)
    if rate_show * 3 * 2.5 < seats:
        print("note: at CONV=%d RATE=%s the offered load is below the seats (Little law): a control run, not the gate" % (conv_show, rate_show))

    print("")
    print("=== VERDICT (arm vs the off run of the same repeat; ratio = arm/off, mean of repeats 1..%d)" % reps)
    arm_ok, refused = {}, []
    for arm in GATE_ARMS:
        pairs, diff_lines, gaps = [], [], 0
        for rep in range(1, reps + 1):
            entry = data.get((arm, rep))
            base = data.get(("off", rep))
            if entry is None or not entry["ok"] or base is None or not base["ok"]:
                gaps += 1
                continue
            problems = pairing_problem(base["doc"], entry["doc"])
            if problems:
                diff_lines.append("off-%d: %s" % (rep, ", ".join(problems)))
                continue
            pairs.append((entry["m"], base["m"]))
        if diff_lines:
            for line in diff_lines:
                print("CRIT %-4s comparison REFUSED (%s) - no delta printed" % (arm, line))
            refused.append(arm)
            arm_ok[arm] = False
            continue
        if gaps or len(pairs) != reps:
            print("CRIT %-4s not judged: %d of %d usable arm/off repeat pairs" % (arm, len(pairs), reps))
            arm_ok[arm] = False
            continue
        lag_rs = [ratio(m["lag_net95"], b["lag_net95"]) for m, b in pairs]
        raw_rs = [ratio(m["lag_raw95"], b["lag_raw95"]) for m, b in pairs]
        tph_rs = [ratio(m["tph"], b["tph"]) for m, b in pairs]
        ttcs_rs = [ratio(m["ttcs95"], b["ttcs95"]) for m, b in pairs]
        sr_ds = [m["sr"] - b["sr"] for m, b in pairs]
        if None in lag_rs or None in raw_rs or None in tph_rs or None in ttcs_rs:
            print("CRIT %-4s comparison REFUSED (an off denominator is 0 or missing)" % arm)
            refused.append(arm)
            arm_ok[arm] = False
            continue
        lag_r, raw_r, tph_r, ttcs_r, sr_d = mean(lag_rs), mean(raw_rs), mean(tph_rs), mean(ttcs_rs), mean(sr_ds)
        net_arm = mean([m["lag_net95"] for m, b in pairs])
        net_off = mean([b["lag_net95"] for m, b in pairs])
        raw_arm = mean([m["lag_raw95"] for m, b in pairs])
        raw_off = mean([b["lag_raw95"] for m, b in pairs])
        tph_arm = mean([m["tph"] for m, b in pairs])
        tph_off = mean([b["tph"] for m, b in pairs])
        ttcs_arm = mean([m["ttcs95"] for m, b in pairs])
        ttcs_off = mean([b["ttcs95"] for m, b in pairs])
        sr_arm = mean([m["sr"] for m, b in pairs])
        sr_off = mean([b["sr"] for m, b in pairs])
        solved_arm = mean([m["solved"] for m, b in pairs])
        solved_off = mean([b["solved"] for m, b in pairs])
        tasks_arm = mean([m["tasks"] for m, b in pairs])
        tasks_off = mean([b["tasks"] for m, b in pairs])
        c_lag = lag_r is not None and lag_r <= LAG_MAX
        c_sr = sr_d is not None and sr_d >= -SR_SLACK
        c_tph = tph_r is not None and tph_r >= TPH_MIN and c_sr
        c_ttcs = ttcs_r is not None and ttcs_r <= TTCS_MAX
        par_ok = sum(1 for rep in range(1, reps + 1) if parity.get((arm, rep)) == "PASS")
        c_par = par_ok == reps
        print("CRIT %-4s parity       %8s  limit %-9s  %-4s" % (
            arm, "%d/%d" % (par_ok, reps), "%d/%d" % (NFIX, NFIX), vd(c_par)))
        print("CRIT %-4s lag p95 net  %8s  limit %-9s  %-4s  net %.1f vs %.1f s (raw %.1f vs %.1f s = %s)" % (
            arm, fx(lag_r), "<= %.2fx" % LAG_MAX, vd(c_lag), net_arm, net_off, raw_arm, raw_off, fx(raw_r)))
        print("CRIT %-4s tasks/hour   %8s  limit %-9s  %-4s  %.1f vs %.1f tasks/h%s" % (
            arm, fx(tph_r), ">= %.2fx" % TPH_MIN, vd(c_tph), tph_arm, tph_off,
            "" if c_sr else " (blocked by the success-rate guard)"))
        print("CRIT %-4s TTCS p95     %8s  limit %-9s  %-4s  %.2f vs %.2f s" % (
            arm, fx(ttcs_r), "<= %.2fx" % TTCS_MAX, vd(c_ttcs), ttcs_arm, ttcs_off))
        print("CRIT %-4s success rate %8s  limit %-9s  %-4s  %.1f%% vs %.1f%% (%.0f/%.0f vs %.0f/%.0f)" % (
            arm, fx(100 * sr_d, "%+.1fpp"), ">= %+.1fpp" % (-100 * SR_SLACK), vd(c_sr),
            100 * sr_arm, 100 * sr_off, solved_arm, tasks_arm, solved_off, tasks_off))
        arm_ok[arm] = c_lag and c_tph and c_ttcs and c_sr and c_par
        print("ARM %s: %s" % (arm, "PASS" if arm_ok[arm] else "FAIL"))

    print("")
    unusable = list(missing) + list(bad_load)
    for key in sorted(parity):
        if parity[key] != "PASS":
            unusable.append("parity %s-%d" % key)
    unusable += ["comparison refused for %s" % arm for arm in refused]
    if unusable:
        print("GATE: FAIL")
        shown = "; ".join(unusable[:14])
        if len(unusable) > 14:
            shown += "; ..."
        print("RESULT: exit 2 - unusable: %s" % shown)
        sys.exit(2)
    failed = [arm for arm in GATE_ARMS if not arm_ok.get(arm)]
    if failed:
        print("GATE: FAIL")
        print("RESULT: exit 1 - criteria failed: %s" % ", ".join(failed))
        sys.exit(1)
    print("GATE: PASS")
    print("RESULT: exit 0 - every arm passes every criterion over repeats 1..%d" % reps)
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print("GATE: FAIL")
        print("RESULT: exit 2 - unusable: the gate itself failed: %r" % (exc,))
        sys.exit(2)
PYEOF
}

mode=${1:-run}
case "$mode" in
  --table-only|table)
    [ $# -ge 2 ] && OUT=$2
    if [ ! -d "$OUT" ]; then echo "paced8: no such results dir: $OUT" >&2; exit 2; fi
    gate_report
    rc=$?
    echo PACED8_DONE
    exit $rc
    ;;
  -h|--help)
    echo "usage: $0 [run]                  full gate: containers, 4 arms, R repeats"
    echo "       $0 --table-only [DIR]     gate on existing results (no containers); R=.. repeat count"
    exit 0
    ;;
  run) ;;
  *)
    echo "paced8: unknown mode: $mode" >&2
    exit 2
    ;;
esac

rm -rf "$OUT"; mkdir -p "$OUT" "$OUT/ab"

if python3 -c "import sys; sys.exit(0 if $RATE*3*2.5 < $SEATS else 1)"; then
  echo "WARNING: offered load is below the seats (Little law); this is a CONTROL run, not the gate (section 4)"
fi
for REP in $(seq 1 $R); do
  nm=off-$REP; run_arm $nm
  ORDER=$(python3 -c "import random; random.seed(9000+$REP); a=['park','edf','both']; random.shuffle(a); print(' '.join(a))")
  for arm in $ORDER; do
    case $arm in
      park) run_arm park-$REP "${P[@]}" ;;
      edf)  run_arm edf-$REP "${E[@]}" ;;
      both) run_arm both-$REP "${P[@]}" "${E[@]}" ;;
    esac
  done
done

gate_report
rc=$?
echo PACED8_DONE
exit $rc
