#!/bin/bash
# FLASH_DFLASH_PP=2 (drafter step outside the graph) vs 1 (in-graph) on the same build, plus the MTP baseline.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-fix5b}
P=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
run() {
  local nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18076 --temperature 0 --keep \
    --scenarios edit --conc 1 --reqs 1 --warm 0 --max-tokens 300 \
    --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "${P[@]}" "$@" 2>&1 | tail -2
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'SpecDecoding|FLASH_DFLASH: drafter' | tail -2
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'dflbatch|dflpp-gate' | head -4
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run dfl1_mtp --env FLASH_DFLASH=0
run dfl1_in   --env FLASH_DFLASH_PP=1 "${DFL[@]}"
run dfl1_out  --env FLASH_DFLASH_PP=2 "${DFL[@]}"
echo DFLPP2_DONE
