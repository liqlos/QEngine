#!/bin/bash
# One GPU block: (1) Wide-64 arms on the w64 build with greedy parity against lookup off,
# (2) the 0A baseline: old fork / migrated / upstream clean, lookup off / on (W8) / W16.
# gpuq job: takes both cards. Results: bench/w64/results/*.json
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
OUT=$REPO/bench/w64/results
mkdir -p $OUT
echo "=== w64 smoke $(date +%H:%M:%S)"
rm -rf /tmp/qe-corpus/w64_smoke; mkdir -p /tmp/qe-corpus/w64_smoke
python3 $REPO/bench/w64/ab.py --name w64_smoke --image qengine:w64-dev --corpus /tmp/qe-corpus/w64_smoke \
  --scenarios repeat --conc 1 --reqs 1 --max-tokens 64 --port 18070 --temperature 0 \
  --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 \
  --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 \
  --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt \
  --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_LMAX=64 2>&1 | tail -8
echo "=== w64 arms $(date +%H:%M:%S)"
IMG=qengine:w64-dev TAG=w64 SCEN=edit,edit2,repeat,fresh,tool REQS=2 MAXTOK=400 CONC=1,4 \
  bash $REPO/bench/w64/matrix_w64.sh 2>&1 | grep -aE '^(===|W[0-9]+ |[a-z]+ +c=|.*identical|MATRIX)' | tail -40
echo "=== 0A baseline $(date +%H:%M:%S)"
IMAGES='qengine:homelab-4a328d6 qengine:2.3.0-mig qengine:2.3.0-up' SCEN=edit,edit2,fresh \
  bash $REPO/bench/w64/matrix0a.sh 2>&1 | grep -aE '^(===|MATRIX)' | tail -30
echo ALL_DONE $(date +%H:%M:%S)
