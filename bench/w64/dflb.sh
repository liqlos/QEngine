#!/bin/bash
# Batched DFlash2 (C>1) A/B: MTP baseline vs DFlash2 C=1 vs DFlash2 batched, the design in docs/DFLASH2-BATCH-IMPL.md.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-sched}
docker ps --format "{{.Names}}" | grep -E "^qe-w64-" | xargs -r docker rm -f; sleep 3  # no leftovers, the engine refuses a shared GPU
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=6 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
M=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
run() {
  nm=$1; shift
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18135 --temperature 0 --keep --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0' "${B[@]}" "$@" 2>&1 | grep -aE 'edit |fresh |agg='
  docker logs "qe-w64-$nm" 2>&1 | grep -acE 'fatal|check failed' > /tmp/dflb_$nm.fatal || true
  docker logs "qe-w64-$nm" 2>&1 | grep -aE 'DFlash2 batched|dflbatch-gate|per-slot' | head -3
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
}
run dflb_mtp --env FLASH_DFLASH=0
run dflb_c1 "${M[@]}" --env FLASH_DFLASH_PP=2
run dflb_batch "${M[@]}" --env FLASH_DFLASH_BATCH=1
echo '=== fatais:'
cat /tmp/dflb_*.fatal 2>/dev/null | tr '\n' ' '; echo
echo DFLB_DONE
