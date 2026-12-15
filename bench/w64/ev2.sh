#!/bin/bash
# EVROWS2: does pricing a dropped row (lambda) beat today's value-proportional budget? 3 reps, randomized.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-ev2}
R=${R:-3}
OUT=/tmp/ev2r; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(20261214); a=['l0']*$R+['l3']*$R+['l6']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31)
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=ev2_${i}_$arm
  case $arm in
    l0) EXTRA=(--env FLASH_PPB_EVDROP=0) ;;
    l3) EXTRA=(--env FLASH_PPB_EVDROP=0.3) ;;
    l6) EXTRA=(--env FLASH_PPB_EVDROP=0.6) ;;
  esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i arm $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18127 --temperature 0 --keep --scenarios edit,repeat --conc 4 --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${EXTRA[@]}" 2>&1 | tail -2
  cp $REPO/bench/w64/results/$nm.json $OUT/ 2>/dev/null || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo '=== STATS'
cd $REPO && python3 bench/w64/stats.py $OUT/*.json --metric agg_tok_s --scenario edit --conc 4 --arm-regex "_[0-9]+_(l0|l3|l6)" --baseline l0 --force 2>&1 | grep -aE "^arm|^l0|^l3|^l6|difference|Welch|bootstrap |verdict" | head -14
echo EV2_DONE
