#!/bin/bash
# Stage orientation vs the asymmetric PCIe: nvidia-smi says GPU0 is 3.0 x4 and GPU1 is 4.0 x16, so a PP split
# puts stage 0 (embed + PLE + n-gram tables, the offload-heavy part) on the SLOW card. Same arm, both orders.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-aimd4}
BASE=(--env FLASH_PAR=pp --env FLASH_MAX_SEQS=8 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run() {
  local nm=$1 gpus=$2; shift 2
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm gpus=$gpus $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18096 --temperature 0 --keep --gpus "$gpus" --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 300 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${BASE[@]}" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a SpecDecoding | tail -1
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
}
run o_2330_01 0,1 --env FLASH_PP_LAYERS=23,17
run o_2330_10 1,0 --env FLASH_PP_LAYERS=23,17
run o_2020_01 0,1 --env FLASH_PP_LAYERS=20,20
run o_2020_10 1,0 --env FLASH_PP_LAYERS=20,20
echo ORIENT_DONE
