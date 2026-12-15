#!/bin/bash
# SM86 profile of the wide-lookup ladder: step cost and acceptance against the row budget,
# the L0 ramp and the draft-count quantum (PP2, split 23/17, greedy, c=1).
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-64-run}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608
    --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=4 --env FLASH_BLK_HI=12)
TABLE=/tmp/profile.tsv; : > $TABLE
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 --keep \
    --scenarios edit,fresh --conc 1 --reqs 2 --warm 1 --max-tokens 300 "${BASE[@]}" "$@" >/dev/null 2>&1
  local line
  line=$(docker logs "qe-w64-$name" 2>&1 | grep -a 'SpecDecoding' | tail -1)
  local sp=""; local lk=""
  sp=$(echo "$line" | sed -n 's/.*Mean acceptance length: \([0-9.]*\).*/\1/p')
  local acc=$(echo "$line" | sed -n 's/.*Accepted: \([0-9]*\) tokens, Drafted: \([0-9]*\) tokens.*/\1/p')
  local steps=$(echo "$line" | sed -n 's/.*, \([0-9]*\) steps)/\1/p')
  local ar=$(echo "$line" | sed -n 's/.*Avg Draft acceptance rate: \([0-9.]*\)%.*/\1/p')
  lk=$(docker logs "qe-w64-$name" 2>&1 | grep -a lkstats | tail -1 | sed -n 's/.*rows\/step=\([0-9.]*\).*match_mean=\([0-9.]*\).*/\1 \2/p')
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "${sp:-0}" "${acc:-0}" "${steps:-0}" "${ar:-0}" "${lk:-0 0}" "$(echo "$line" | cut -c1-40)" >> $TABLE
  echo "$name done $(date +%H:%M:%S)"
  docker rm -f "qe-w64-$name" >/dev/null 2>&1
  sleep 2
}
run prof_off
run prof_w8  "${LK[@]}" --env FLASH_BLK_LMAX=8
run prof_w16 "${LK[@]}" --env FLASH_BLK_LMAX=16
run prof_w32 "${LK[@]}" --env FLASH_BLK_LMAX=32
run prof_w48 "${LK[@]}" --env FLASH_BLK_LMAX=48
run prof_w60 "${LK[@]}" --env FLASH_BLK_LMAX=60
run prof_w16q "${LK[@]}" --env FLASH_BLK_LMAX=16 --env FLASH_BLK_Q=4
run prof_w32q "${LK[@]}" --env FLASH_BLK_LMAX=32 --env FLASH_BLK_Q=4
run prof_w32l0 "${LK[@]}" --env FLASH_BLK_LMAX=32 --env FLASH_BLK_L0=8
run prof_w32l04 "${LK[@]}" --env FLASH_BLK_LMAX=32 --env FLASH_BLK_L0=4
echo '--- name  mean_acc  accepted  steps  accept_rate  rows/step match_mean'
cat $TABLE
echo PROFILE_DONE
