#!/bin/bash
# Wide-64 A/B: lookup off vs W8 / W16 / W32 / W64 on the migrated 2.3.0 + W64 build, PP2 INT6, split 23/17.
# Every arm: own corpus, greedy, same fixtures and order; parity.py compares each arm with lookup off.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
OUT=$REPO/bench/w64/results
IMG=${IMG:-qengine:w64-dev}
TAG=${TAG:-w64}
mkdir -p $OUT
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=${SEQS:-4} --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12)
SCEN=${SCEN:-edit,edit2,repeat,fresh,tool}
REQS=${REQS:-2}
MAXTOK=${MAXTOK:-400}
run() {
  local name=$1 image=$2; shift 2
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$image" --corpus $cdir \
     --scenarios $SCEN --conc ${CONC:-1,4} --reqs $REQS --max-tokens $MAXTOK --port 18070 \
     --temperature ${TEMP:-0} "${BASE[@]}" "$@" 2>&1 | tail -12
  sleep 5
}
run ${TAG}_off "$IMG"
for W in 8 16 32 64; do
  run ${TAG}_w$W "$IMG" "${LK[@]}" --env FLASH_BLK_LMAX=$W --env FLASH_BLK_Q=1
done
echo '=== parity ==='
P=0
for W in 8 16 32 64; do
  python3 $REPO/bench/w64/parity.py $OUT/${TAG}_off.json $OUT/${TAG}_w$W.json && echo "W$W parity ok" || { echo "W$W PARITY FAIL"; P=1; }
done
echo MATRIX_W64_DONE parity_fail=$P
