# NOTE (2026-12-14 09:37): the KF4 checkpoint weights were DELETED at the owner's request.
# This script needs /app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 and will fail without it.
# The measurements it produced are recorded in docs/W64.md section 17 and bench/w64/results/kf*.json.#!/bin/bash
# KF4 vs INT6 on the AGENT WORKLOAD: the check is solved tasks per hour through the deterministic checks,
# because parity on six greedy replies says nothing about the quality of a different quantisation.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r12}
R=${R:-3}
KF4=/app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207
OUT=/tmp/kfq; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(777001); a=['int6']*$R+['kf4']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=kfq_${i}_$arm
  case $arm in int6) E=() ;; kf4) E=(--env QE_MODEL=$KF4) ;; esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port $((18150 + i)) --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${E[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:$((18150 + i)) --slots 6 --tasks 80 --turns 3 --max-tokens 200 --token-len 6000 --warm 2 --seeds 424242 --out $OUT/$arm-$i.json 2>&1 | grep -aE 'solved:|tasks/hour|check pass'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
arms = {}
for p in sorted(glob.glob('/tmp/kfq/*.json')):
    a = os.path.basename(p).rsplit('-',1)[0]
    d = json.load(open(p))
    r = d.get('rates', {}); c = d.get('counts', {})
    arms.setdefault(a, []).append((r.get('tasks_per_hour'), r.get('success_rate'), r.get('check_pass_rate'), c.get('solved'), c.get('tasks'), d['ttft']['p50_s']*1000, d['latency']['ttcs_p95_s']))
print('%-5s n  tasks/h  solved%%  checks%%  solved/tasks  TTFT p50  TTCS p95' % 'arm')
for a, v in sorted(arms.items()):
    m = [st.mean(x[i] for x in v if x[i] is not None) for i in range(7)]
    print('%-5s %d  %7.1f  %5.1f%%  %6.1f%%  %d/%d        %5.0f ms  %5.2f s' % (a, len(v), m[0], 100*m[1], 100*m[2], int(m[3]), int(m[4]), m[5], m[6]))
PYEOF
echo KFQ_DONE
