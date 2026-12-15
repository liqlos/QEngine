#!/bin/bash
# The one axis left unexplored: does the lookup path (which gives 3.2-3.4x on copying fixtures) move GOODPUT on the
# agent workload? We measured it on tok/s fixtures and on edit/repeat shapes, never on tasks per hour.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r15}
R=${R:-3}
OUT=/tmp/lkg; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(31415); a=['lk0']*$R+['lk1']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_BLK_HI=12 --env FLASH_BLK_LMAX=31 --env FLASH_BLK_Q=1)
LK=(--env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=lkg_${i}_$arm
  case $arm in
    lk0) E=(--env FLASH_PP_LOOKUP=0) ;;
    lk1) E=(--env FLASH_PP_LOOKUP=1) ;;
  esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port $((18220 + i)) --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${LK[@]}" "${E[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:$((18220 + i)) --slots 6 --tasks 80 --turns 3 --max-tokens 200 --token-len 12000 --warm 2 --seeds 777777 --out $OUT/$arm-$i.json 2>&1 | grep -aE 'solved:|tasks/hour'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
a={}
for p in sorted(glob.glob('/tmp/lkg/*.json')):
    arm=os.path.basename(p).rsplit('-',1)[0]
    d=json.load(open(p)); r=d.get('rates',{})
    a.setdefault(arm,[]).append((r.get('tasks_per_hour'), r.get('success_rate'), d['ttft']['p50_s']*1000, d['latency']['ttcs_p95_s']))
print('%-4s n  tasks/h  solved%%  TTFT p50  TTCS p95' % 'arm')
for arm,v in sorted(a.items()):
    m=[st.mean(x[i] for x in v) for i in range(4)]
    print('%-4s %d  %7.1f  %5.1f%%  %5.0f ms  %5.2f s' % (arm, len(v), m[0], 100*m[1], m[2], m[3]))
PYEOF
echo LKG_DONE
