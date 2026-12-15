#!/bin/bash
# Before touching prod: (a) is the default path still byte-identical, (b) does FLASH_BLK_LMAX=31 beat the shipped 8
# at the PRODUCTION config (4 slots, lookup on, mtp-k 2, corpus)?
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=qengine:w64-r18
OUT=/tmp/prodcfg; rm -rf $OUT; mkdir -p $OUT
echo '=== A: regress (default path, byte identity)'
IMG=$IMG TAG=r18 bash $REPO/bench/w64/regress.sh 2>&1 | tail -4
echo '=== B: prod-config A/B'
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=12 --env FLASH_PREFIX_GB=0.5 --env FLASH_PP_LOOKUP=1)
L=(--env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
i=0
for arm in l8 l31 l8 l31; do
  i=$((i+1)); nm=prod_${i}_$arm
  case $arm in l8) E=(--env FLASH_BLK_LMAX=8) ;; l31) E=(--env FLASH_BLK_LMAX=31) ;; esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image $IMG --corpus $cdir --port $((18260 + i)) --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${E[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:$((18260 + i)) --slots 4 --tasks 60 --turns 3 --max-tokens 200 --token-len 12000 --warm 2 --seeds 5150 --out $OUT/$arm-$i.json 2>&1 | grep -aE 'solved:|tasks/hour'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
a={}
for p in sorted(glob.glob('/tmp/prodcfg/*.json')):
    arm=os.path.basename(p).rsplit('-',1)[0]
    d=json.load(open(p)); r=d.get('rates',{})
    a.setdefault(arm,[]).append((r.get('tasks_per_hour'), r.get('success_rate'), d['ttft']['p50_s']*1000))
for arm,v in sorted(a.items()):
    m=[st.mean(x[i] for x in v) for i in range(3)]
    print('%-4s n=%d tasks/h %.1f  solved %.1f%%  TTFT %.0f ms' % (arm, len(v), m[0], 100*m[1], m[2]))
PYEOF
echo PRODCFG_DONE
