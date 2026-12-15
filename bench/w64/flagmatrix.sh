#!/bin/bash
# flagmatrix: for every new feature flag, does turning it ON change the reply at c=1 where it must not, and does the
# all-off baseline match the reference image byte for byte? One image, many arms - the guard against cross-bugs.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-all}
REF_IMG=${REF_IMG:-qengine:w64-ks32}
OUT=/tmp/flagmx; rm -rf $OUT; mkdir -p $OUT
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
OFF=(--env FLASH_PP_LOOKUP=0 --env FLASH_PPB_EVROWS=0 --env FLASH_PF_ROUND=0 --env FLASH_BATCH_INVARIANT=0 --env FLASH_HC_DEC_MAX=64 --env FLASH_DFLASH_PP=0 --env FLASH_DFLASH_BATCH=0 --env FLASH_LK_EMA=0 --env FLASH_LK_COST=0 --env FLASH_DRF_T=0 --env FLASH_DMTP=0 --env FLASH_DRF_WARM=0)
run() {
  nm=$1; img=$2; shift 2
  cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
  echo "=== $nm $(date +%H:%M:%S)"
  python3 $REPO/bench/w64/ab.py --name "$nm" --image "$img" --corpus $cdir --port 18123 --temperature 0 --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 200 --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${BASE[@]}" "${OFF[@]}" "$@" 2>&1 | tail -2
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  sleep 2
}
run fm_ref "$REF_IMG"
run fm_base "$IMG"
KNOWN=$(python3 "$REPO/bench/w64/flag_names.py" 2>/dev/null || echo "")
for spec in "FLASH_PP_LOOKUP=1" "FLASH_PPB_EVROWS=1" "FLASH_PF_ROUND=1" "FLASH_BATCH_INVARIANT=1" "FLASH_HC_DEC_MAX=40" "FLASH_DFLASH_PP=2" "FLASH_DFLASH_BATCH=1" "FLASH_LK_EMA=1" "FLASH_LK_COST=1" "FLASH_DRF_T=1.0" "FLASH_DMTP=1"; do
  fname=${spec%%=*}
  if [ -n "$KNOWN" ] && ! echo " $KNOWN " | grep -q " $fname "; then echo "SKIP unknown flag $fname (not in bench/w64/flags.py)"; continue; fi
  nm=fm_$(echo $spec | tr '=.' '__')
  run $nm "$IMG" --env "$spec"
done
echo '=== MATRIX'
cd $REPO && python3 - <<'PYEOF'
import glob, json, os
def replies(p):
    d = json.load(open(p))
    out = []
    for g in d.get('groups', []):
        for r in g.get('requests', []) or g.get('replies', []):
            out.append((r.get('text') or r.get('reply') or '').strip())
    return out
ref = None
rows = []
for p in sorted(glob.glob('/tmp/flagmx/results/fm_*.json') or glob.glob('/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/fm_*.json')):
    nm = os.path.basename(p)[:-5]
    try:
        rs = replies(p)
    except Exception as e:
        rows.append((nm, 'ERR', str(e)[:40])); continue
    if nm == 'fm_ref': ref = rs
    rows.append((nm, len(rs), rs))
for nm, n, rs in rows:
    if nm == 'fm_ref':
        print('%-22s n=%d  reference' % (nm, n if isinstance(n, int) else 0)); continue
    same = (ref is not None and rs == ref)
    print('%-22s n=%s  %s' % (nm, n, 'IDENTICAL to reference' if same else 'DIFFERS from reference'))
PYEOF
echo FLAGMX_DONE
