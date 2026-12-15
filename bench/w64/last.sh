# NOTE (2026-12-14 09:37): the KF4 checkpoint weights were DELETED at the owner's request.
# This script needs /app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 and will fail without it.
# The measurements it produced are recorded in docs/W64.md section 17 and bench/w64/results/kf*.json.#!/bin/bash
# Two last open questions in one job: (a) does FLASH_DRF_WARM=0 revive the DFlash2 C=1 arm, (b) A-KF vs INT6 at the same arms.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r12}
KF4=/app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run() {
  nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18144 --temperature 0 --keep --scenarios edit --conc 1,4 --reqs 2 --max-tokens 300 --args '--max-ctx 400K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "$@" 2>&1 | grep -aE 'edit |NOT READY' | head -4
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
}
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
echo '--- (a) DFlash2 C=1 without the warmup guard'
run g_dfl_nowarm --mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_PP=2 --env FLASH_DRF_WARM=0
echo '--- (b) A-KF vs INT6, same arms'
run g_int6
run g_kf4 --env QE_MODEL=$KF4
echo GUARD_AND_KF_DONE
