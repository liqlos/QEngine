#!/bin/bash
# The cross-bug guard, three parts on ONE image: (1) default path byte-identical to the pre-change reference,
# (2) every feature flag toggled alone changes nothing where it must not, (3) the batched DFlash2 arm boots.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-all2}
REF_IMG=${REF_IMG:-qengine:w64-ks32}
export IMG REF_IMG
echo '### PART 1: regress (default env) vs the reference image'
IMG=$REF_IMG TAG=ref bash $REPO/bench/w64/regress.sh 2>&1 | grep -aE "VERDICT|reference|captured"
IMG=$IMG TAG=all2 bash $REPO/bench/w64/regress.sh 2>&1 | grep -aE "VERDICT|reference|captured"
echo '### PART 2: flag matrix (each flag alone, c=1)'
IMG=$IMG bash $REPO/bench/w64/flagmatrix.sh 2>&1 | grep -aE "IDENTICAL|DIFFERS|^fm_|MATRIX"
echo '### PART 3: batched DFlash2 boots and drafts'
nm=dflb_smoke
cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18125 --temperature 0 --keep --scenarios edit --conc 2 --reqs 2 --max-tokens 200 --mount /data/dflash2:/dflash2:ro --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors --env FLASH_DFLASH_BATCH=1 2>&1 | tail -3
docker logs "qe-w64-$nm" 2>&1 | grep -aE "DFlash2 batched|dflbatch|per-slot rings|fatal|check failed" | head -6
docker logs "qe-w64-$nm" 2>&1 | grep -acE "fatal|check failed"
docker rm -f "qe-w64-$nm" >/dev/null 2>&1
echo ALLDONE
