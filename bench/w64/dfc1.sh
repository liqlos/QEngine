#!/bin/bash
# Does the tap fix restore DFlash2 C=1? The deciding arm from docs/DFLASH2-C1-BISECT.md section 6.
# PASS: per-stream >= 270 and AL >= 2.6 against MTP 317.4 on the same image/k. Broken = 96.1.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r13}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run() {
  nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18160 --temperature 0 --keep --scenarios edit --conc 1 --reqs 2 --max-tokens 300 --args '--max-ctx 400K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "$@" 2>&1 | grep -aE 'edit |NOT READY' | head -2
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'stats.*acceptance|Mean acceptance' | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
}
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
run fix_mtp
run fix_c1 --mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_PP=2 --env FLASH_DRF_WARM=0
echo DFC1_DONE
