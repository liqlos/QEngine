#!/bin/bash
# The free 4.3 %: the stage split point. 23/17 is our default; the peer-card arithmetic says a better split is worth ~4 %.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-cur}
R=${R:-2}
OUT=/tmp/split; rm -rf $OUT; mkdir -p $OUT
ARMS="23_17 22_18 24_16 21_19"
ORDER=$(python3 -c "import random; random.seed(8642); a=[x for x in '$ARMS'.split() for _ in range($R)]; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_MAX_SEQS=8 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31)
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=sp_${i}_$arm
  a=${arm%_*}; b=${arm#*_}
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i split $a/$b $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18132 --temperature 0 --keep --scenarios edit,repeat --conc 4 --reqs 2 --max-tokens 400 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" --env FLASH_PP_LAYERS=$a,$b 2>&1 | tail -3
  cp $REPO/bench/w64/results/$nm.json $OUT/ 2>/dev/null || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
arms = {}
for p in sorted(glob.glob('/tmp/split/*.json')):
    a = os.path.basename(p).rsplit('_',1)[0].split('_',2)[-1] + '/' + os.path.basename(p).rsplit('_',1)[1][:-5]
    d = json.load(open(p))
    gs = {g.get('name'): g.get('agg_tok_s') or g.get('per_stream_tok_s') for g in d.get('groups', [])}
    arms.setdefault(a, []).append(gs)
for a, v in sorted(arms.items()):
    keys = sorted({k for x in v for k in x if k})
    print('%-6s n=%d  ' % (a, len(v)) + '  '.join('%s %.1f' % (k, st.mean([x[k] for x in v if x.get(k) is not None])) for k in keys))
PYEOF
echo SPLIT_DONE
