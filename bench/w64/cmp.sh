#!/bin/bash
# The same prompt in TP2 (single-sequence path) and PP (batched path), one draft per step:
# compare the block's own output (anchor + chain), positions, ring tags and a tap-row hash.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-cmp}
COMMON=(--env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=1 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_DEBUG=1)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --warm 0 --max-tokens 40 \
    --args "--max-ctx 840K --mtp-k 1 --metrics-host 0.0.0.0" "${COMMON[@]}" "$@" 2>&1 | tail -2
  docker logs "qe-w64-$name" > /tmp/cmp_$name.log 2>&1; grep -aE 'dfldbg|SpecDecoding' /tmp/cmp_$name.log | head -8
  docker rm -f "qe-w64-$name" >/dev/null 2>&1
  sleep 3
}
run cmp_tp --env FLASH_PAR=tp "${DFL[@]}"
run cmp_pp --env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 "${DFL[@]}" --env FLASH_DFLASH_PP=1
echo CMP_DONE
