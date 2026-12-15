#!/bin/bash
# 0A baseline: our old fork (4a328d6) vs upstream v2.3.0 (df5f18d) vs the migrated fork (68e7021).
# PP2 INT6, split 23/17, 4 seats, greedy, 400 tokens; lookup off / on (W8) / W16 (the widest today).
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
OUT=$REPO/bench/w64/results
mkdir -p $OUT
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8)
run() {
  local name=$1 image=$2; shift 2
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$image" --corpus $cdir \
     --scenarios ${SCEN:-edit,edit2,fresh} --conc 1,4 --reqs 2 --max-tokens 400 --port 18070 \
     --temperature 0 "${BASE[@]}" "$@" 2>&1 | tail -10
  sleep 5
}
for IMG in ${IMAGES:-qengine:homelab-4a328d6 qengine:2.3.0-mig}; do
  TAG=$(echo $IMG | sed 's/.*://; s/[.]//g')
  run ${TAG}_lkoff "$IMG"
  run ${TAG}_lkon  "$IMG" "${LK[@]}"
  run ${TAG}_lk16  "$IMG" "${LK[@]}" --env FLASH_BLK_LMAX=16 --env FLASH_BLK_HI=12
done
echo MATRIX0A_DONE
