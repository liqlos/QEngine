#!/bin/bash
# Decisive batch: (1) k_bmeta alone on top of 5ccad1a at W32; (2) the EMA width policy at W16/W32 and cold.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
run() {
  nm=$1 img=$2 scen=$3 reqs=$4 warm=$5 mtok=$6; shift 6
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $img $scen $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$img" --corpus $cdir --port 18099 --temperature 0 --keep --scenarios $scen --conc 1 --reqs $reqs --warm $warm --max-tokens $mtok --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "$@" 2>&1 | tail -2
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'lkstats|lkdrop' | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run k_kbm_w32  qengine:kbm      edit,repeat 2 0 400 --env FLASH_BLK_LMAX=32
run k_ema16   qengine:w64-ema  edit,repeat 2 0 400 --env FLASH_BLK_LMAX=32 --env FLASH_LK_EMA=1
run k_ema_cold qengine:w64-ema edit,repeat 1 0 300 --env FLASH_BLK_LMAX=32 --env FLASH_LK_EMA=1
echo KDEC_DONE
