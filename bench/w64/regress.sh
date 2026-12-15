#!/bin/bash
# regress.sh: the cross-bug guard for 'a big pile of code that is supposed to be off'.
# Runs a FIXED corpus with DEFAULT env (no feature flags at all) and compares the reply bytes with the reference.
# Rule: every merge of a feature patch must pass this on the new image; a FAIL means the patch changed the
# default path even with its flag off.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-all}
TAG=${TAG:-$(basename $IMG | tr ':' '_')}
PORT=${PORT:-18124}
REF=${REF:-$REPO/bench/w64/ref/replies_ref.txt}
mkdir -p $REPO/bench/w64/ref /tmp/regress
cdir=/tmp/qe-corpus/reg_$TAG; rm -rf $cdir; mkdir -p $cdir
echo "=== regress $IMG tag=$TAG $(date +%H:%M:%S)"
# default env only: PP2, 4 slots, MTP k=2, no lookup, no EVROWS, no prefill rounds, no invariants
python3 $REPO/bench/w64/ab.py --name "reg_$TAG" --image "$IMG" --corpus $cdir --port $PORT --temperature 0 \
  --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 200 \
  --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' \
  --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 \
  --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 2>&1 | tail -3
docker rm -f "qe-w64-reg_$TAG" >/dev/null 2>&1
python3 - <<PYEOF
import json, glob, hashlib, os
tag = os.environ['TAG']
p = '/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/reg_%s.json' % tag
d = json.load(open(p))
texts = []
for g in d.get('groups', []):
    for r in (g.get('requests') or g.get('replies') or []):
        texts.append((r.get('text') or r.get('reply') or '').strip())
blob = chr(10).join(texts)
h = hashlib.sha256(blob.encode()).hexdigest()[:16]
ref = '/home/aleksei/Projects/homelab/ai/qengine/bench/w64/ref/replies_ref.txt'
print('requests captured:', len(texts), 'sha256[:16]:', h)
if os.path.exists(ref):
    want = open(ref).read().strip()
    print('reference        :', want)
    print('VERDICT:', 'PASS (default path unchanged)' if want == h else 'FAIL (default path CHANGED)')
else:
    open(ref, 'w').write(h)
    print('reference written:', h, '(this image is the new baseline)')
PYEOF
echo REGRESS_DONE
