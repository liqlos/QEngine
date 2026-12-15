#!/bin/bash
# Decisive correctness gate for the wide lookup path:
#  (A) lookup ON but the corpus empty (no match is possible, rows stay 1 + MTP) vs lookup OFF -> must be token-identical;
#  (B) logprobs on the first divergence of a matching arm (near-tie diagnosis).
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-64-run}
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
run() {
  local name=$1; shift
  local cdir=/tmp/qe-corpus/$name
  rm -rf $cdir; mkdir -p $cdir
  echo "=== $name $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$name" --image "$IMG" --corpus $cdir --port 18070 --temperature 0 "${BASE[@]}" "$@" 2>&1 | tail -4
  sleep 4
}
# (A) empty corpus, lookup on, W16: no match can be found, so the row shape equals lookup off
run gate_off --scenarios fresh,tool --conc 1 --reqs 2 --max-tokens 400
run gate_on_empty --scenarios fresh,tool --conc 1 --reqs 2 --max-tokens 400 \
  --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_LK_STATS=1 \
  --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_LMAX=16 --env FLASH_BLK_Q=1
# (B) logprobs at the first divergence of a matching arm on fresh
run lp_off --scenarios fresh --conc 1 --reqs 1 --max-tokens 200 --logprobs 3
run lp_w8 --scenarios fresh --conc 1 --reqs 1 --max-tokens 200 --logprobs 3 \
  --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 \
  --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8 \
  --env FLASH_BLK_LMAX=8 --env FLASH_BLK_Q=1
echo '--- (A) empty-corpus gate:'
python3 - <<'PY'
import json
a=json.load(open('/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/gate_off.json'))
b=json.load(open('/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/gate_on_empty.json'))
def idx(d):
    return {(g['scenario'],g['concurrency'],i):(r.get('text') or '') for g in d['groups'] for i,r in enumerate(g['requests'])}
x,y=idx(a),idx(b)
same=sum(1 for k in x if x[k]==y.get(k))
print('empty-corpus gate: %d/%d identical' % (same,len(x)))
for k in x:
    if x[k]!=y.get(k):
        p=next((i for i in range(min(len(x[k]),len(y[k]))) if x[k][i]!=y[k][i]),None)
print('  lkstats:', (b.get('lkstats') or ['-'])[-1][:120])
PY
echo '--- (B) near-tie:'
python3 $REPO/bench/w64/lp_cmp.py $REPO/bench/w64/results/lp_off.json $REPO/bench/w64/results/lp_w8.json
echo GATE_DONE
