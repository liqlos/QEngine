#!/bin/bash
# Does the wide path need FLASH_HC_DEC_MAX = MAXM (64), or is 32 enough? The audit says our PR branches carry 32
# while the tree defaults to 64, so one of them is wrong and it must be decided by a measurement.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r13}
R=${R:-2}
OUT=/tmp/hcm; rm -rf $OUT; mkdir -p $OUT
ORDER=$(python3 -c "import random; random.seed(5551); a=['m64']*$R+['m32']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=hcm_${i}_$arm
  case $arm in m64) E=(--env FLASH_HC_DEC_MAX=64) ;; m32) E=(--env FLASH_HC_DEC_MAX=32) ;; esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port $((18170 + i)) --temperature 0 --keep --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 300 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${E[@]}" 2>&1 | grep -aE 'edit |fresh |NOT READY'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
a = {}
for p in sorted(glob.glob('/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/hcm_*.json')):
    arm = 'm32' if p.endswith('m32.json') else 'm64'
    d = json.load(open(p))
    for g in d.get('groups', []):
        a.setdefault((arm, g.get('scenario'), g.get('concurrency')), []).append(g.get('agg_tok_s'))
for k in sorted(a):
    v = [x for x in a[k] if x]
    print('%-4s %-6s c=%s  n=%d  mean %.1f' % (k[0], k[1], k[2], len(v), st.mean(v) if v else 0))
PYEOF
echo HCM_DONE
