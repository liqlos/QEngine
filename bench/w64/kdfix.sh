#!/bin/bash
# Does filling every planned row with the block's drafts fix the PP acceptance?
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-kd}
COMMON=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_PP=1 --env FLASH_DFLASH_PP_NEXT=1)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep --scenarios edit,fresh --conc 1 --reqs 1 --warm 0 --max-tokens 300 \
    --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "${COMMON[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'SpecDecoding' | tail -2
  docker rm -f "qe-w64-$name" >/dev/null 2>&1
  sleep 3
}
run kdfix_mtp --env FLASH_DFLASH=0
run kdfix_dfl "${DFL[@]}"
echo KDFIX_DONE
