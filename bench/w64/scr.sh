#!/bin/bash
# fresh-only vs edit-only: does the drafter work on a first request, or only on a long-lived one?
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-pos}
BASE=(--env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --mount /data/dflash2:/dflash2:ro
      --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=6 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5
      --env FLASH_DFLASH_PP=1 --env FLASH_DFLASH_DEBUG=1)
r() {
  local nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18073 --temperature 0 --keep \
    --scenarios "$@" --conc 1 --reqs 1 --warm 0 --max-tokens 300 "${BASE[@]}" >/dev/null 2>&1
  echo "--- $nm"
  docker logs "qe-w64-$nm" 2>&1 | grep -a 'SpecDecoding' | tail -2
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'dflbatch|dflpp|dflctx|dfldbg' | head -6
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
}
r dflx_fresh fresh
r dflx_edit edit
echo SCR_DONE
