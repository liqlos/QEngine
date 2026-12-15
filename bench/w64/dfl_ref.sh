#!/bin/bash
# The reference DFlash2 measurement (TP2, the supported single-sequence path) against MTP, then PP with the fix.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-fix2}
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "$@" 2>&1 | tail -4
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'DFLASH: drafter|SpecDecoding|fatal' | tail -3
  docker rm -f "qe-w64-$name" >/dev/null 2>&1
  sleep 3
}
T=(--env FLASH_PAR=tp --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
P=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run p_mtp "${P[@]}" --env FLASH_DFLASH=0
run p_dfl "${P[@]}" "${DFL[@]}" --env FLASH_DFLASH_PP=1
echo '--- table:'
cd $REPO && python3 bench/w64/summary.py p_mtp p_dfl 2>&1 | tail -6
echo DFL_REF_DONE
