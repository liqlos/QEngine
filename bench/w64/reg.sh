#!/bin/bash
# Regression of the default path after the WIP DFlash2 batch code: MTP only, must match the earlier arm.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-dfl2}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_DFLASH=0)
rm -rf /tmp/qe-corpus/pp20_mtp4; mkdir -p /tmp/qe-corpus/pp20_mtp4
echo "=== pp20_mtp4 $(date +%H:%M:%S)"
python3 $REPO/bench/w64/ab.py --name pp20_mtp4 --image "$IMG" --corpus /tmp/qe-corpus/pp20_mtp4 --port 18070 --temperature 0 --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 "${BASE[@]}" 2>&1 | tail -4
cd $REPO && python3 bench/w64/parity.py bench/w64/results/pp20_mtp2.json bench/w64/results/pp20_mtp4.json | tail -2
echo REG_DONE
