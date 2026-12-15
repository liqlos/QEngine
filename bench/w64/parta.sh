#!/bin/bash
# (A) DFlash2 PP on ONE build: MTP / PP=1 / PP=2, edit then fresh, c=1.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-aimd4}
P20=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
run() {
  local nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18092 --temperature 0 --keep --scenarios edit,fresh --conc 1 --reqs 1 --warm 0 --max-tokens 300 --args '--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0' "${P20[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a SpecDecoding | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run a_mtp --env FLASH_DFLASH=0
run a_in  "${DFL[@]}" --env FLASH_DFLASH_PP=1
run a_out "${DFL[@]}" --env FLASH_DFLASH_PP=2
echo PARTA_DONE
