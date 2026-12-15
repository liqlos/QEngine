#!/bin/bash
# (A) greedy parity with logprobs: the divergent token's probability gap at the first difference (fresh).
# (B) repeat-shaped arms on the fixed fixture: off / W8 / W16 / W32 / W43, c=1 and c=4.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
OUT=$REPO/bench/w64/results
IMG=${IMG:-qengine:w64-dev}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12)
run() {
  local name=$1 image=$2; shift 2
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$image" --corpus $cdir --port 18070 --temperature 0 "${BASE[@]}" "$@" 2>&1 | tail -6
  sleep 4
}
run lp_off "$IMG" --scenarios fresh --conc 1 --reqs 1 --max-tokens 200 --logprobs 3
run lp_w8  "$IMG" --scenarios fresh --conc 1 --reqs 1 --max-tokens 200 --logprobs 3 "${LK[@]}" --env FLASH_BLK_LMAX=8
for W in 8 16 32 43; do
  run rep_w$W "$IMG" --scenarios repeat --conc 1,4 --reqs 2 --max-tokens 400 "${LK[@]}" --env FLASH_BLK_LMAX=$W --env FLASH_BLK_Q=1
done
run rep_off "$IMG" --scenarios repeat --conc 1,4 --reqs 2 --max-tokens 400
echo PARITY_LP_DONE
