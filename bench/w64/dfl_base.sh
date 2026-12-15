#!/bin/bash
# DFlash2 in this environment: does the drafter load at all, and does it beat MTP?
#   tp2_mtp   - FLASH_PAR=tp, FLASH_DFLASH=0 (MTP chain)
#   tp2_dfl   - FLASH_PAR=tp, FLASH_DFLASH=1, drafter from /dflash2 (RadixArk/Qwen4-35B-A3B-Dflash2)
#   pp20_*    - the same two on a tap-aligned 20/20 pipeline split (all 5 tap layers on the last stage)
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-64-run}
BASE=(--env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 "${BASE[@]}" "$@" 2>&1 | tail -4
  echo "--- drafter log:"
  docker logs "qe-w64-$name" 2>&1 | grep -aiE 'dflash|dfl|draft head|MTP drafts' | head -4
  sleep 4
}
run tp2_mtp --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --env FLASH_PAR=tp --env FLASH_DFLASH=0
run tp2_dfl --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --env FLASH_PAR=tp "${DFL[@]}"
run pp20_mtp --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_DFLASH=0
run pp20_dfl --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 "${DFL[@]}"
echo '--- summary:'
cd $REPO && python3 bench/w64/summary.py tp2_mtp tp2_dfl pp20_mtp pp20_dfl 2>&1 | tail -6
echo DFL_BASE_DONE
