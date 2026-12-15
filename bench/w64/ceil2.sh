#!/bin/bash
# Second ceiling: name the kernel family. Boundary inside 41..49, then one env per family at m=49.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-dec33}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  nm=$1; shift
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18109 --temperature 0 --keep --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 300 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "$@" 2>&1 | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run e_w44 --env FLASH_BLK_LMAX=44
run e_w46 --env FLASH_BLK_LMAX=46
run e_w47 --env FLASH_BLK_LMAX=47
run e_w48 --env FLASH_BLK_LMAX=48
run e_w48_now8s --env FLASH_BLK_LMAX=48 --env QE_W8S=0
run e_w48_hoist --env FLASH_BLK_LMAX=48 --env QE_W8_HOIST=1
run e_w48_w4hx1 --env FLASH_BLK_LMAX=48 --env QE_W4HX_MODE=1
run e_w48_half64 --env FLASH_BLK_LMAX=48 --env QE_W4HX_HALF=64
run e_w48_rows9 --env FLASH_BLK_LMAX=48 --env FLASH_ROWS_GEMV=9 --env FLASH_ROWS_GEMM=9
echo CEIL2_DONE
