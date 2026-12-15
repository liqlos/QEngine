#!/bin/bash
# Production check: does the engine survive and stay fast under its OWN default host-RAM plan (8 GB prefixes + 48 GB
# archive = 56 GB of plan on a 62.7 GB box), and does the new startup line actually print?
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r14}
OUT=/tmp/memplan; rm -rf $OUT; mkdir -p $OUT
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
run() {
  nm=$1; shift
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18210 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "$@" >/dev/null 2>&1
  echo '-- startup lines:'
  docker logs "qe-w64-$nm" 2>&1 | grep -aE "host budget|archive pool|pinning held" | head -3
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:18210 --slots 6 --tasks 80 --turns 3 --max-tokens 200 --token-len 12000 --warm 2 --seeds 909090 --out $OUT/$nm.json 2>&1 | grep -aE 'solved:|tasks/hour'
  echo '-- memory during the run:'
  docker logs "qe-w64-$nm" 2>&1 | grep -aE "pinning held|MemAvailable" | head -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
}
run mem_default
run mem_low --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5
echo MEMPLAN_DONE
