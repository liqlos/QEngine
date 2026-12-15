#!/bin/bash
# Stage split 23/17 vs 22/18 under a middle load (3 requests per slot), 3 reps randomized.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-cur}
R=${R:-3}
OUT=/tmp/split2; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(777); a=['23_17']*$R+['22_18']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_MAX_SEQS=8 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31)
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=s2_${i}_$arm
  a=${arm%_*}; b=${arm#*_}
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i split $a/$b $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18134 --temperature 0 --keep --scenarios edit,repeat --conc 4 --reqs 3 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" --env FLASH_PP_LAYERS=$a,$b 2>&1 | grep -aE 'edit |repeat '
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo SPLIT2_DONE
