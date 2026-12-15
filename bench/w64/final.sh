#!/bin/bash
# Final round: (A) the DFlash2 PP comparison re-run on ONE build (MTP / PP=1 / PP=2),
# (B) the adaptive width with the ppb feedback fix against fixed W16, cold and warm fixtures.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-aimd3}
PP20=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
PP23=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608)
LKE=(--env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_HI=12)
run() {
  local nm=$1 scen=$2 reqs=$3 warm=$4 mtok=$5 args=$6 port=$7; shift 7
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port $port --temperature 0 --keep --scenarios $scen --conc 1 --reqs $reqs --warm $warm --max-tokens $mtok --args "$args" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" 2>&1 | grep -a SpecDecoding | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
echo '--- A: dflash2 on one build (PP 20/20)'
run f_mtp edit,fresh 1 0 300 '--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0' 18090 "${PP20[@]}" --env FLASH_DFLASH=0
run f_in  edit,fresh 1 0 300 '--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0' 18090 "${PP20[@]}" "${DFL[@]}" --env FLASH_DFLASH_PP=1
run f_out edit,fresh 1 0 300 '--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0' 18090 "${PP20[@]}" "${DFL[@]}" --env FLASH_DFLASH_PP=2
echo '--- B: adaptive width with the ppb feedback (cold fixture)'
run g_w16  edit,repeat 1 0 300 '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' 18091 "${PP23[@]}" "${LK[@]}" "${LKE[@]}" --env FLASH_BLK_LMAX=16
run g_aimd edit,repeat 1 0 300 '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' 18091 "${PP23[@]}" "${LK[@]}" "${LKE[@]}" --env FLASH_BLK_LMAX=63 --env FLASH_LK_AIMD=1
echo '--- B2: adaptive width (warm fixture)'
run g_w16w  edit,edit2,repeat,fresh,tool 2 1 400 '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' 18091 "${PP23[@]}" "${LK[@]}" "${LKE[@]}" --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16
run g_aimdw edit,edit2,repeat,fresh,tool 2 1 400 '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' 18091 "${PP23[@]}" "${LK[@]}" "${LKE[@]}" --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=63 --env FLASH_LK_AIMD=1
echo FINAL_DONE
