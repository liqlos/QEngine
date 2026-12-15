#!/bin/bash
# E2: the row budget spent by value (FLASH_PPB_EVROWS) against the best fixed widths, 4 slots aggregate.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-ks32}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  nm=$1; shift
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep --scenarios edit,repeat --conc 4 --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'lkstats|lkdrop' | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
}
run e2_l8        --env FLASH_BLK_LMAX=8
run e2_l16       --env FLASH_BLK_LMAX=16
run e2_ev_a4     --env FLASH_BLK_LMAX=31 --env FLASH_PPB_EVROWS=1
run e2_ev_a2     --env FLASH_BLK_LMAX=31 --env FLASH_PPB_EVROWS=1 --env FLASH_PPB_AHEAD=2 --env FLASH_PPB_EVCEIL=64
echo E2_DONE
