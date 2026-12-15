#!/bin/bash
# Cold-fixture check of the adaptive width (start at 16) against fixed 16 and lookup off.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-aimd2}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12)
run() {
  local nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18086 --temperature 0 --keep \
    --scenarios edit,repeat --conc 1 --reqs 1 --warm 0 --max-tokens 300 \
    --args "--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0" "${BASE[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a 'SpecDecoding' | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run a2_w16  ${LK[@]} --env FLASH_BLK_LMAX=16
run a2_aimd ${LK[@]} --env FLASH_BLK_LMAX=63 --env FLASH_LK_AIMD=1
run a2_aimd24 ${LK[@]} --env FLASH_BLK_LMAX=63 --env FLASH_LK_AIMD=1 --env FLASH_LK_WDEF=24 --env FLASH_LK_WMAX=32
echo A2_DONE
