#!/bin/bash
# Why does the lookup arm die under the agentload workload? Keep the container and dump its log.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-hc40}
nm=dbg_w16
cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18115 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16 >/dev/null 2>&1
sleep 4
python3 $REPO/bench/agentload.py --url http://127.0.0.1:18115 --slots 4 --tasks 40 --turns 3 --max-tokens 200 --token-len 6000 --warm 1 --seeds 11 2>&1 | tail -10
echo '--- container log ---'
docker logs "qe-w64-$nm" 2>&1 | grep -aiE 'fatal|error|CHECK|abort|nan|fault|oom|out of memory|assert|terminate' | tail -20
docker logs "qe-w64-$nm" 2>&1 | tail -15
docker rm -f "qe-w64-$nm" >/dev/null 2>&1
echo DBGDIE_DONE
