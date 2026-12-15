#!/bin/bash
# The clean EVROWS A/B the report review demanded: SAME width (LMAX=31), only the row budget differs.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-ev2}
R=${R:-3}
OUT=/tmp/evclean; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(2026); a=['ev0']*$R+['ev1']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=8 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31)
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=evc_${i}_$arm
  case $arm in ev0) E=(--env FLASH_PPB_EVROWS=0) ;; ev1) E=(--env FLASH_PPB_EVROWS=1) ;; esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i arm $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18133 --temperature 0 --keep --scenarios edit,repeat --conc 4 --reqs 3 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${E[@]}" 2>&1 | tail -3
  cp $REPO/bench/w64/results/$nm.json $OUT/ 2>/dev/null || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo '=== STATS'
cd $REPO && python3 bench/w64/stats.py $OUT/*.json --metric agg_tok_s --scenario edit --conc 4 --arm-regex "_[0-9]+_(ev0|ev1)" --baseline ev0 2>&1 | grep -aE "^arm|^ev0|^ev1|difference|Welch|bootstrap |verdict|config" | head -14
echo EVC_DONE
