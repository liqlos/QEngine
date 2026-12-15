#!/bin/bash
# Four arms to separate the two causes of the fresh/tool divergence:
#   d_off     lookup off, no corpus allocation
#   d_off2    lookup off, same again (determinism control)
#   d_ring    corpus RING allocated (128 MB VRAM) but lookup off (FLASH_PP_LOOKUP=0)
#   d_on      lookup on, empty corpus dir (picks, offered 0 in the log)
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-64-run}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --scenarios fresh,tool --conc 1 --reqs 2 --max-tokens 400 "${BASE[@]}" "$@" 2>&1 | tail -3
  sleep 4
}
RING=(--env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env QE_CORPUS_FILE=/corpus/replies.txt)
run d_off
run d_off2
run d_ring --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_PP_LOOKUP=0
run d_on "${RING[@]}" --env FLASH_PP_LOOKUP=1 --env FLASH_BLK_LMAX=16 --env FLASH_BLK_Q=1
echo '--- pairs:'
cd $REPO && python3 bench/w64/parity.py bench/w64/results/d_off.json bench/w64/results/d_off2.json | tail -2
python3 bench/w64/parity.py bench/w64/results/d_off.json bench/w64/results/d_ring.json | tail -3
python3 bench/w64/parity.py bench/w64/results/d_off.json bench/w64/results/d_on.json | tail -2
echo DIVERGE_DONE
