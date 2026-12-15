#!/bin/bash
# FLASH_LK_COST=1 (cost model over candidate widths) against fixed W16, cold and warm fixtures.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-cost}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12)
run() {
  nm=$1; scen=$2; reqs=$3; warm=$4; mtok=$5; port=$6; shift 6
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port $port --temperature 0 --keep --scenarios $scen --conc 1 --reqs $reqs --warm $warm --max-tokens $mtok --args "--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0" "${B[@]}" "${L[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a SpecDecoding | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run c_w16 edit,repeat 1 0 300 18095 --env FLASH_BLK_LMAX=16
run c_cost edit,repeat 1 0 300 18095 --env FLASH_BLK_LMAX=63 --env FLASH_LK_COST=1
run c_w16w edit,edit2,repeat,fresh,tool 2 1 400 18095 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16
run c_costw edit,edit2,repeat,fresh,tool 2 1 400 18095 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=63 --env FLASH_LK_COST=1
echo COST_DONE
