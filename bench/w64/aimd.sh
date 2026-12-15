#!/bin/bash
# Hybrid width policy (FLASH_LK_AIMD) against the best fixed widths, on two fixtures:
#   cold = one request per scenario, 300 tokens, no warm-up (the ladder2 fixture, optimum W16)
#   warm = two requests per scenario, 400 tokens, FLASH_BLK_Q=1 (the matrix fixture, wider pays)
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-aimd}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12)
run() {
  local nm=$1 scen=$2 reqs=$3 warm=$4 mtok=$5; shift 5
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18079 --temperature 0 --keep \
    --scenarios $scen --conc 1 --reqs $reqs --warm $warm --max-tokens $mtok \
    --args "--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0" "${BASE[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a 'SpecDecoding' | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
COLD='edit,repeat'
WARM='edit,edit2,repeat,fresh,tool'
# cold fixture: off / fixed 16 / fixed 32 / aimd
run aimd_c_off  $COLD 1 0 300
run aimd_c_w16  $COLD 1 0 300 ${LK[@]} --env FLASH_BLK_LMAX=16
run aimd_c_w32  $COLD 1 0 300 ${LK[@]} --env FLASH_BLK_LMAX=32
run aimd_c_aimd $COLD 1 0 300 ${LK[@]} --env FLASH_BLK_LMAX=63 --env FLASH_LK_AIMD=1
# warm fixture: off / fixed 16 / fixed 32 / fixed 63 (wide) / aimd
run aimd_w_off  $WARM 2 1 400 --env FLASH_BLK_Q=1
run aimd_w_w16  $WARM 2 1 400 --env FLASH_BLK_Q=1 ${LK[@]} --env FLASH_BLK_LMAX=16
run aimd_w_w32  $WARM 2 1 400 --env FLASH_BLK_Q=1 ${LK[@]} --env FLASH_BLK_LMAX=32
run aimd_w_w63  $WARM 2 1 400 --env FLASH_BLK_Q=1 ${LK[@]} --env FLASH_BLK_LMAX=63
run aimd_w_aimd $WARM 2 1 400 --env FLASH_BLK_Q=1 ${LK[@]} --env FLASH_BLK_LMAX=63 --env FLASH_LK_AIMD=1
echo AIMD_DONE
