#!/bin/bash
# A/B on the SAME warm fixture that produced 871 tok/s at W32 (w64c_w32.json): pre-audit build vs post-audit build.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  local nm=$1 img=$2; shift 2
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $img $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$img" --corpus $cdir --port 18093 --temperature 0 --keep --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${BASE[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a SpecDecoding | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run ab_pre_w32  qengine:w64-64-run "${LK[@]}" --env FLASH_BLK_LMAX=32
run ab_post_w32 qengine:w64-fix5b "${LK[@]}" --env FLASH_BLK_LMAX=32
run ab_post_w16 qengine:w64-fix5b "${LK[@]}" --env FLASH_BLK_LMAX=16
echo WARMAB_DONE
