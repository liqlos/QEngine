#!/bin/bash
# P0 measurements from the focused prompt: (1) real interconnect, (2) goodput baseline off vs W31.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-dec33}
echo '=== TOPO ==='
bash $REPO/bench/w64/topo.sh 2>&1 | tail -25 || echo 'topo failed'
echo '=== GOODPUT ==='
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31)
arm() {
  nm=$1; shift
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "--- $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18110 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "$@" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:18110 --slots 4 --tasks 16 --turns 3 --max-tokens 200 --token-len 6000 --warm 1 --seeds 2 --out $REPO/bench/w64/results/gp_$nm.json 2>&1 | tail -18
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
}
arm off
arm w31 "${L[@]}"
echo '--- compare:'
python3 $REPO/bench/agentload.py --compare $REPO/bench/w64/results/gp_off.json $REPO/bench/w64/results/gp_w31.json 2>&1 | tail -20
echo GP_DONE
