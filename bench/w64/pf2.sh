#!/bin/bash
# Prefill rounds with SMALL chunks (the 16K pass was the problem), plus the corpus-on-PP test that never ran.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-all2}
R=${R:-2}
OUT=/tmp/pf2; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(99); a=['off']*$R+['on4k']*$R+['on2k']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16)
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=pf2_${i}_$arm
  case $arm in
    off)  EXTRA=(--env FLASH_PF_ROUND=0) ;;
    on4k) EXTRA=(--env FLASH_PF_ROUND=1 --env FLASH_PF_PASS_ROWS=4096) ;;
    on2k) EXTRA=(--env FLASH_PF_ROUND=1 --env FLASH_PF_PASS_ROWS=2048) ;;
  esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i arm $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18126 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${EXTRA[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:18126 --slots 4 --tasks 60 --turns 3 --max-tokens 200 --token-len 6000 --warm 2 --seeds $i --out $OUT/$arm-$i.json 2>&1 | grep -aE 'tasks/hour|TTFT p50|TTCS p95'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
arms = {}
for p in sorted(glob.glob('/tmp/pf2/*.json')):
    a = os.path.basename(p).rsplit('-',1)[0]
    d = json.load(open(p))
    arms.setdefault(a, []).append((d['rates']['tasks_per_hour'], d['ttft']['p50_s']*1000, d['latency']['ttcs_p95_s']))
for a, v in sorted(arms.items()):
    print('%-6s n=%d  tasks/h %7.1f  TTFT p50 %6.0f ms  TTCS p95 %5.2f s' % (a, len(v), st.mean(x[0] for x in v), st.mean(x[1] for x in v), st.mean(x[2] for x in v)))
PYEOF
echo PF2_DONE
