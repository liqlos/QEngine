#!/bin/bash
# Prefill timer at BURST load: off vs timer, 3 reps, randomized. Guards against the two failure modes we hit:
# a stale container holding the GPUs, and a slow GPU-memory release between arms (both make an arm fail in seconds).
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-sched}
R=${R:-3}
OUT=/tmp/pfb; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(919); a=['off']*$R+['timer']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
clean() { docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 15; }
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16)
run_arm() {
  local nm=$1 arm=$2 seed=$3; shift 3
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port ${PORT:-18138} --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "$@" >/dev/null 2>&1
  sleep 5
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:${PORT:-18138} --slots 4 --tasks 60 --turns 3 --max-tokens 200 --token-len 6000 --warm 2 --seeds $seed --out $OUT/$arm-$seed.json 2>&1 | grep -aE 'tasks/hour|TTFT:'
  clean
}
clean
i=0
for arm in $ORDER; do
  i=$((i+1))
  case $arm in
    off)   EXTRA=(--env FLASH_PF_TIMER=0) ;;
    timer) EXTRA=(--env FLASH_PF_TIMER=1 --env FLASH_PF_ITL_MS=120 --env FLASH_PF_SLICE=2048) ;;
  esac
  ok=0
  for attempt in 1 2 3; do
    echo "=== run $i arm $arm attempt $attempt $(date +%H:%M:%S)"
    PORT=$((18138 + attempt * 2))
    run_arm pfb_${i}_${arm}_${attempt} "$arm" "$i" "${EXTRA[@]}"
    [ -s "$OUT/$arm-$i.json" ] && { ok=1; break; }
    echo "  arm $i ($arm) produced no result, retrying"
    clean
  done
  [ $ok -eq 1 ] || echo "  arm $i ($arm): FAILED after 3 attempts"
done
echo '=== STATS'
cd $REPO && for m in tasks_per_hour ttft_p50_s ttft_p95_s ttcs_p95_s; do echo "-- $m"; python3 bench/w64/stats.py $OUT/*.json --metric $m --arm-regex "(off|timer)-[0-9]" --baseline off --force 2>&1 | grep -aE "^arm|^off|^timer|difference|Welch|bootstrap |verdict" | head -6; done
echo PFB_DONE
