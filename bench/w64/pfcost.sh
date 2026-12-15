#!/bin/bash
# The kill-test docs/LEVER-SEPPIA.md asks for: how much does ONE extra row cost in the PREFILL path?
# If 128 rows cost <= 25 ms and t(128)/t(32) <= 1.8, verifying wide rounds on the prefill path is worth building.
# Method: two prompt lengths at c=1 (slots 1, 6 tasks each) -> t(8000)-t(2000) over 6000 rows = ms/row.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r15}
OUT=/tmp/pfcost; rm -rf $OUT; mkdir -p $OUT
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
run() {
  nm=$1; len=$2
  local cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm len=$len $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18240 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:18240 --slots 1 --tasks 6 --turns 1 --max-tokens 32 --token-len $len --warm 1 --seeds 4242 --out $OUT/$nm.json 2>&1 | grep -aE 'TTFT:'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
}
run pf2k 2000
run pf8k 8000
python3 - <<'PYEOF'
import json
a=json.load(open('/tmp/pfcost/pf2k.json')); b=json.load(open('/tmp/pfcost/pf8k.json'))
t2=a['ttft']['p50_s']*1000; t8=b['ttft']['p50_s']*1000
slope=(t8-t2)/6000.0
print('ttft p50: 2000 -> %.1f ms, 8000 -> %.1f ms' % (t2,t8))
print('per-row prefill cost: %.4f ms' % slope)
print('=> 128 rows: %.1f ms, 64 rows: %.1f ms, 33 rows: %.1f ms' % (slope*128, slope*64, slope*33))
print('VERDICT:', 'BUILD IT' if slope*128 <= 25 and (slope*128)/(slope*32) <= 1.8 else 'KILL (too expensive)')
PYEOF
echo PFCOST_DONE
