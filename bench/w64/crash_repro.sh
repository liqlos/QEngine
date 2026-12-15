#!/bin/bash
# Reproduce the migrated-build crash (FLASH_BLK_LMAX=16, c=4) with the full container log kept.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
rm -rf /tmp/qe-corpus/crash2; mkdir -p /tmp/qe-corpus/crash2
python3 $REPO/bench/w64/ab.py --name crash2 --image qengine:2.3.0-mig --corpus /tmp/qe-corpus/crash2 --scenarios edit --conc 4 --reqs 4 --max-tokens 400 --port 18072 --temperature 0 --keep --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_LMAX=16 2>&1 | tail -4
docker logs qe-w64-crash2 > /tmp/crash.log 2>&1
docker rm -f qe-w64-crash2 >/dev/null 2>&1
echo '--- first CUDA error / fatal in the log:'
grep -anE 'CUDA error|fatal|CHECK failed|invalid' /tmp/crash.log | head -12
echo '--- last lkstats:'
grep -a lkstats /tmp/crash.log | tail -2
echo CRASH_REPRO2_DONE
