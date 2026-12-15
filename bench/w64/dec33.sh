#!/bin/bash
# Second ceiling: is it the decode->prefill GEMM switch at 33 rows (QE_DEC_GEMM) or the wider NT tiles?
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-dec33}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  nm=$1; shift
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18108 --temperature 0 --keep --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 300 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "$@" 2>&1 | tail -2
  docker logs "qe-w64-$nm" 2>&1 | grep -a lkstats | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run d_w31            --env FLASH_BLK_LMAX=31
run d_w48_def        --env FLASH_BLK_LMAX=48
run d_w48_nodecgemm  --env FLASH_BLK_LMAX=48 --env QE_DEC_GEMM=0
run d_w48_dec65      --env FLASH_BLK_LMAX=48 --env QE_DEC_GEMM=65
run d_w40            --env FLASH_BLK_LMAX=40
echo DEC33_DONE
