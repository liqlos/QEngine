#!/bin/bash
# Randomized, interleaved A/B: off / W16 / W31 x 3 repeats in a seeded shuffle, so drift cannot align with an arm.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-ks32}
R=${R:-3}
TASKS=${TASKS:-60}
OUT=/tmp/abrand; rm -rf $OUT; mkdir -p $OUT
ARMS="off w16 w31"
ORDER=$(python3 -c "import random; random.seed(1234); a=['off']*$R+['w16']*$R+['w31']*$R; random.shuffle(a); print(' '.join(a))")
echo "order: $ORDER"
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
i=0
for arm in $ORDER; do
  i=$((i+1))
  nm=ab_${i}_$arm
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  case $arm in
    off) EXTRA=() ;;
    w16) EXTRA=("${L[@]}" --env FLASH_BLK_LMAX=16) ;;
    w31) EXTRA=("${L[@]}" --env FLASH_BLK_LMAX=31) ;;
  esac
  echo "=== run $i arm $arm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18119 --temperature 0 --keep --scenarios edit --conc 1 --reqs 1 --max-tokens 8 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${EXTRA[@]}" >/dev/null 2>&1
  sleep 4
  python3 $REPO/bench/agentload.py --url http://127.0.0.1:18119 --slots 4 --tasks $TASKS --turns 3 --max-tokens 200 --token-len 6000 --warm 2 --seeds $i --out $OUT/$arm-$i.json 2>&1 | grep -aE 'solved:|tasks/hour'
  docker logs "qe-w64-$nm" 2>&1 | grep -acE 'fatal|check failed' > $OUT/$arm-$i.fatal || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 3
done
echo '=== STATS ==='
python3 - <<'EOF'
import json,glob,math,statistics as st
def ci(xs):
    n=len(xs); m=st.mean(xs); s=st.stdev(xs) if n>1 else 0.0
    se=s/math.sqrt(n) if n else 0.0
    t={2:12.71,3:4.30,4:3.18,5:2.78,6:2.57}.get(n,1.96)
    return m, se, (m-t*se, m+t*se)
arms={}
for f in sorted(glob.glob('/tmp/abrand/*.json')):
    a=f.split('/')[-1].rsplit('-',1)[0]
    d=json.load(open(f))
    arms.setdefault(a,[]).append(d['rates']['tasks_per_hour'])
base=None
for a,xs in arms.items():
    m,se,(lo,hi)=ci(xs)
    print('%-4s n=%d  %8.1f tasks/h  se=%6.1f  CI95=[%7.1f, %7.1f]  runs=%s' % (a,len(xs),m,se,lo,hi,[round(v,1) for v in xs]))
    if a=='off': base=(m,se)
if base:
    for a,xs in arms.items():
        if a=='off': continue
        m,se,_=ci(xs)
        d=m-base[0]; ds=math.sqrt(se*se+base[1]*base[1])
        print('%-4s - off: %+7.1f tasks/h (%+.1f %%), se_diff=%.1f, %s' % (a,d,100*d/base[0],ds,'CI excludes 0' if abs(d)>1.96*ds else 'inside noise'))
EOF
echo ABRAND_DONE
