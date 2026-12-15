#!/bin/bash
# Reproduce the W31 c=2 zero-token arm alone, keep the container, dump its log.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-ema}
nm=cc_w31_keep
cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18105 --temperature 0 --keep --scenarios repeat --conc 2 --reqs 2 --max-tokens 200 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31 2>&1 | tail -4
echo '--- container log (faults, errors, gates) ---'
docker logs "qe-w64-$nm" 2>&1 | grep -aiE 'fatal|error|fault|nan|CHECK|abort|stop|eos|limit|rows|cap|skip' | tail -20
echo '--- tail ---'
docker logs "qe-w64-$nm" 2>&1 | tail -12
echo KEEP_DONE
