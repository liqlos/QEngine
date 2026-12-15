#!/bin/bash
# One short PP 20/20 run with the batched drafter and FLASH_DFLASH_DEBUG=1: what the block sees and drafts.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
rm -rf /tmp/qe-corpus/dbgpp; mkdir -p /tmp/qe-corpus/dbgpp
echo "=== dbg_pp $(date +%H:%M:%S)"
python3 $REPO/bench/w64/ab.py --name dbg_pp --image qengine:w64-dbg3 --corpus /tmp/qe-corpus/dbgpp --port 18070 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 120 --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" \
  --env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 \
  --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_PP=1 --env FLASH_DFLASH_DEBUG=1 \
  --mount /data/dflash2:/dflash2:ro 2>&1 | tail -3
echo '--- dflbatch lines:'
docker logs qe-w64-dbg_pp 2>&1 | grep -aE 'dflbatch|dflpref|dflctx|dflpp-gate' | head -20
echo '--- drafter/spec:'
docker logs qe-w64-dbg_pp 2>&1 | grep -aiE 'DFLASH: drafter|SpecDecoding' | head -3
docker rm -f qe-w64-dbg_pp >/dev/null 2>&1
echo DBG_PP_DONE
