#!/bin/bash
# DFlash2 in PP, C=1: the batched step's block chain (up to k drafts) against the MTP chain, same k.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-dfl2}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=6 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_PP=1)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "${BASE[@]}" "$@" 2>&1 | tail -4
  echo '--- drafter:'
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'DFLASH|drafter on stage' | head -3
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'SpecDecoding|fatal|error' | tail -3
  docker rm -f "qe-w64-$name" >/dev/null 2>&1
  sleep 3
}
run ppk6_mtp --env FLASH_DFLASH=0
run ppk6_dfl "${DFL[@]}"
echo '--- table:'
cd $REPO && python3 bench/w64/summary.py ppk6_mtp ppk6_dfl 2>&1 | tail -4
echo DFL_PP2_DONE
