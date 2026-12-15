#!/bin/bash
# Paced goodput + fairness: the first realistic latency picture. Arrivals drain at 0.5 task/s, 6 slots, 60 tasks.
# Arms: lookup off vs W16, 2 repeats randomized. Metrics: tasks/hour, TTFT p50/p95, TTCS p50/p95, fairness vs baseline.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-cur}
R=${R:-2}
OUT=/tmp/paced; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(555); a=['off']*$R+['w16']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16)
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=paced_${i}_$arm
  case $arm in off) EXTRA=() ;; w16) EXTRA=("${L[@]}") ;; esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i arm $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18128 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${EXTRA[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:18128 --slots 6 --tasks 60 --turns 3 --max-tokens 200 --token-len 6000 --warm 2 --seeds $i --arrivals drain --arrival-rate 0.5 --out $OUT/$arm-$i.json 2>&1 | grep -aE 'tasks/hour|TTFT|TTCS|queue|fairness: service|fairness: vs'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
arms = {}
for p in sorted(glob.glob('/tmp/paced/*.json')):
    a = os.path.basename(p).rsplit('-',1)[0]
    d = json.load(open(p))
    f = d.get('fairness', {}) or {}
    sv = f.get('service', {}) or {}
    arms.setdefault(a, []).append((d['rates']['tasks_per_hour'], d['ttft']['p50_s']*1000, d['ttft']['p95_s']*1000,
                                   d['latency']['ttcs_p50_s'], d['latency']['ttcs_p95_s'], d['queue_delay']['p95_s'],
                                   sv.get('p95_s'), (d.get('paced') or {}).get('mean_in_flight')))
print('%-5s n  tasks/h  TTFT p50/p95 ms   TTCS p50/p95 s   queue p95 s  svc p95 s  inflight' % 'arm')
for a, v in sorted(arms.items()):
    m = [st.mean(x[i] for x in v if x[i] is not None) if any(x[i] is not None for x in v) else None for i in range(8)]
    print('%-5s %d  %7.1f  %5.0f/%5.0f    %5.2f/%5.2f    %6.1f      %s      %s' % (a, len(v), m[0], m[1], m[2], m[3], m[4], m[5], ('%.1f' % m[6]) if m[6] else '-', ('%.1f' % m[7]) if m[7] else '-'))
PYEOF
echo PACED_DONE
