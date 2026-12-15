#!/bin/bash
# Does the wide arm lose because the KV region rarely fits the planned rows? Same warm fixture, but the pool is
# dedicated to one slot (FLASH_MAX_SEQS=1) and/or the archive is larger, so fits_now() has room for 33/49/65 rows.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-fix5b}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  local nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18094 --temperature 0 --keep --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'SpecDecoding|lkstats' | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run r_s1_w16 --env FLASH_MAX_SEQS=1 --env FLASH_KV_ARCHIVE_GB=10 "${BASE[@]}" "${LK[@]}" --env FLASH_BLK_LMAX=16
run r_s1_w32 --env FLASH_MAX_SEQS=1 --env FLASH_KV_ARCHIVE_GB=10 "${BASE[@]}" "${LK[@]}" --env FLASH_BLK_LMAX=32
run r_s1_w64 --env FLASH_MAX_SEQS=1 --env FLASH_KV_ARCHIVE_GB=10 "${BASE[@]}" "${LK[@]}" --env FLASH_BLK_LMAX=63
run r_s4_w32 --env FLASH_MAX_SEQS=4 --env FLASH_KV_ARCHIVE_GB=10 "${BASE[@]}" "${LK[@]}" --env FLASH_BLK_LMAX=32
echo REGION_DONE
