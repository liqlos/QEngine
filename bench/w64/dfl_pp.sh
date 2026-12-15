#!/bin/bash
# DFlash2 in PP: the 20/20 split (all five tap layers on the last stage) with and without the drafter.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-dfl}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 "${BASE[@]}" "$@" 2>&1 | tail -4
  echo '--- drafter lines:'
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'DFLASH|draft head|drafter' | head -4
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'SpecDecoding' | tail -2
  docker rm -f "qe-w64-$name" >/dev/null 2>&1
  sleep 3
}
run pp20_mtp2 --env FLASH_DFLASH=0
run pp20_dfl2 --mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors
echo '--- pairs:'
cd $REPO && python3 bench/w64/parity.py bench/w64/results/pp20_mtp2.json bench/w64/results/pp20_dfl2.json | tail -3
echo DFL_PP_DONE
