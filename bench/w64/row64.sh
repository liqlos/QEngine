#!/bin/bash
# After the NT_LAUNCH fix: does 33+ rows become correct and fast? Ladder + parity + concurrency.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-row64}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  nm=$1 conc=$2; shift 2
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18106 --temperature 0 --keep --scenarios edit,edit2,repeat,fresh --conc $conc --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "$@" 2>&1 | tail -2
  docker logs "qe-w64-$nm" 2>&1 | grep -a lkstats | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
# row ceiling after the fix: 17 / 32 / 33 / 49 / 61 rows at c=1
run f_off 1
run f_w16 1 "${L[@]}" --env FLASH_BLK_LMAX=16
run f_w31 1 "${L[@]}" --env FLASH_BLK_LMAX=31
run f_w32 1 "${L[@]}" --env FLASH_BLK_LMAX=32
run f_w48 1 "${L[@]}" --env FLASH_BLK_LMAX=48
run f_w61 1 "${L[@]}" --env FLASH_BLK_LMAX=63
# concurrency: 2 and 4 slots (multi-segment launches now above 32 rows)
run g_off 4
run g_w16 4 "${L[@]}" --env FLASH_BLK_LMAX=16
run g_w31 4 "${L[@]}" --env FLASH_BLK_LMAX=31
echo ROW64_DONE
