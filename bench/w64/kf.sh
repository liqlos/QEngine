# NOTE (2026-12-14 09:37): the KF4 checkpoint weights were DELETED at the owner's request.
# This script needs /app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 and will fail without it.
# The measurements it produced are recorded in docs/W64.md section 17 and bench/w64/results/kf*.json.#!/bin/bash
# A-KF vs INT6 confirmation: 3 reps each, randomized, PP 20/20, edit at c=1 and c=4.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r12}
R=${R:-3}
OUT=/tmp/kf; rm -rf $OUT; mkdir -p $OUT
KF4=/app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207
ORDER=$(python3 -c "import random; random.seed(12321); a=['int6']*$R+['kf4']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
i=0
for arm in $ORDER; do
  i=$((i+1)); nm=kf_${i}_$arm
  case $arm in int6) E=() ;; kf4) E=(--env QE_MODEL=$KF4) ;; esac
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== run $i $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18145 --temperature 0 --keep --scenarios edit --conc 1,4 --reqs 2 --max-tokens 300 --args '--max-ctx 400K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${E[@]}" 2>&1 | grep -aE 'edit |NOT READY'
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1; sleep 12
done
echo '=== TABLE'
python3 - <<'PYEOF'
import glob, json, os, statistics as st
arms = {}
for p in sorted(glob.glob('/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/kf_*.json')):
    b = os.path.basename(p)[:-5]
    arm = 'kf4' if b.endswith('kf4') else 'int6'
    d = json.load(open(p))
    for g in d.get('groups', []):
        arms.setdefault((arm, g.get('concurrency')), []).append(g.get('agg_tok_s'))
for k in sorted(arms):
    v = [x for x in arms[k] if x]
    print('%-5s c=%s n=%d mean %.1f' % (k[0], k[1], len(v), st.mean(v) if v else 0))
PYEOF
echo KF_DONE
