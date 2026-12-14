#!/bin/bash
# SCHED-QUEUE gate (docs/SCHED-QUEUE.md section 4): 8 seats, --conv concurrent conversations, paced arrivals.
# Arms: off / park (FLASH_SLOT_PARK) / edf (FLASH_ADM_EDF) / both, 3 repeats; each repeat has its own off run,
# which is also its --ar-baseline. Every arm also runs the 4 greedy fixtures through ab.py for parity.py (4/4).
#
# queue p95 is start_lag p95 (task start minus its scheduled arrival, agentload tasks[].start_lag_s): the
# queue_delay.p95_s of the JSON is measured from run start and at 60 tasks / 0.5 task/s is the arrival schedule
# itself (docs/SCHED-QUEUE.md section 1.3), not queueing. The gate is printed by the table at the end.
set -u
REPO=/data/qe-wt/mig230
IMG=${IMG:-qengine:w64-cur}
R=${R:-3}
SEATS=${SEATS:-8}          # engine seats (FLASH_MAX_SEQS)
CONV=${CONV:-8}            # concurrent conversations; must be > SEATS for a server-side queue (section 4)
RATE=${RATE:-0.5}          # task/s: the literal W64 8.3 load; the gate arm uses CONV=16 RATE=1.5
TOOL=${TOOL:-5}            # tool pause between turns (s); > FLASH_PARK_MS so park can act
TASKS=${TASKS:-60}
OUT=${OUT:-/tmp/paced8}; rm -rf $OUT; mkdir -p $OUT $OUT/ab
PORT=${PORT:-18130}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=$SEATS --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
P=(--env FLASH_SLOT_PARK=1 --env FLASH_PARK_MS=3000 --env FLASH_PARK_MIN_TOKENS=1024)
E=(--env FLASH_ADM_EDF=1 --env FLASH_ADM_SLO_MS=5000)

# one arm: start the engine with the arm's env, run the 4 parity fixtures, then the paced load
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
    | grep -aE 'tasks/hour|TTFT p50|TTCS p95|queue p95|fairness: (service p95|vs baseline)' || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
}

if python3 -c "import sys; sys.exit(0 if $RATE*3*2.5 < $SEATS else 1)"; then
  echo "WARNING: offered load is below the seats (Little's law); this is a CONTROL run, not the gate (section 4)"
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

echo '=== PARITY (4 greedy fixtures, per repeat vs off)'
for REP in $(seq 1 $R); do
  for arm in park edf both; do
    if python3 $REPO/bench/w64/parity.py $OUT/ab/off-$REP.json $OUT/ab/$arm-$REP.json >/tmp/parity-$arm-$REP.txt 2>&1; then
      echo "parity $arm-$REP: PASS (4/4)"
    else
      echo "parity $arm-$REP: FAIL"; tail -3 /tmp/parity-$arm-$REP.txt
    fi
  done
done

echo '=== TABLE (mean of the repeats; queue = start_lag p95, arrival-relative)'
python3 - "$OUT" "$CONV" "$RATE" <<'PYEOF'
import glob, json, os, statistics as st, sys
out, conv, rate = sys.argv[1], sys.argv[2], sys.argv[3]
arms = {}
for p in sorted(glob.glob(os.path.join(out, '*.json'))):
    a = os.path.basename(p).rsplit('-', 1)[0]
    if a not in ('off', 'park', 'edf', 'both'):
        continue
    d = json.load(open(p))
    tasks = d.get('tasks') or []
    lag = [t.get('start_lag_s') for t in tasks if t.get('start_lag_s') is not None]
    lag.sort()
    q95 = lag[min(len(lag) - 1, int(0.95 * len(lag)))] if lag else None
    f = d.get('fairness') or {}
    b = f.get('baseline') or {}
    arms.setdefault(a, []).append((d['rates']['tasks_per_hour'], (d.get('ttft') or {}).get('p50_s'),
                                   (d.get('ttft') or {}).get('p95_s'), (d.get('latency') or {}).get('ttcs_p50_s'),
                                   (d.get('latency') or {}).get('ttcs_p95_s'), q95, (d.get('queue_delay') or {}).get('p95_s'),
                                   (d.get('paced') or {}).get('mean_in_flight'), b.get('share_above')))
print('%-5s n  tasks/h   TTFT p50/p95 ms   TTCS p50/p95 s   lag p95 s  (run-rel p95 s)  inflight  slow-vs-off' % 'arm')
for a in ('off', 'park', 'edf', 'both'):
    v = arms.get(a) or []
    if not v:
        continue
    m = [st.mean(x[i] for x in v if x[i] is not None) if any(x[i] is not None for x in v) else None for i in range(9)]
    print('%-5s %d  %7.1f   %5.0f/%5.0f       %4.2f/%4.2f      %6.1f    (%6.1f)          %s       %s' % (
        a, len(v), m[0], 1000 * (m[1] or 0), 1000 * (m[2] or 0), m[3] or 0, m[4] or 0, m[5] or 0, m[6] or 0,
        ('%.1f' % m[7]) if m[7] is not None else '-', ('%.0f%%' % (100 * m[8])) if m[8] is not None else '-'))
off = arms.get('off') or []
if off:
    q0 = st.mean(x[5] for x in off if x[5] is not None)
    t0 = st.mean(x[0] for x in off)
    for a in ('park', 'edf', 'both'):
        v = arms.get(a) or []
        if not v:
            continue
        q1 = st.mean(x[5] for x in v if x[5] is not None)
        t1 = st.mean(x[0] for x in v)
        print('gate %-4s: lag p95 %.1f -> %.1f s (%+.0f%%), tasks/h %.1f -> %.1f (%+.1f%%)' % (
            a, q0, q1, 100 * (q1 / q0 - 1) if q0 else 0, t0, t1, 100 * (t1 / t0 - 1)))
    print('note: at CONV=%d RATE=%s the offered load may be below the seats: a control run shows ~0 by design' % (
        int(conv), rate))
PYEOF
echo PACED8_DONE
