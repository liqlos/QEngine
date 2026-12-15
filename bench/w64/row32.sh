#!/bin/bash
# row32.sh - the two arms of docs/ROW32-PROBE.md in one run:
#   w31: FLASH_BLK_LMAX=31 -> 32 verify rows (correct, fast)
#   w32: FLASH_BLK_LMAX=32 -> 33 verify rows (wrong text, accept 0.466)
# both on the warm fixture with FLASH_ROW32=1; the [row32] lines are grepped, diffed side by side, and a
# decision-table verdict is printed. If the probed arms do not diverge, w32 is re-run with FLASH_ROW32=0 to show
# whether the probe itself hides the bug.
#
# Safe to run twice: its own port (18103), its own corpus dir per arm, its own containers (removed first and on
# exit); it writes NOTHING inside the repo - logs, JSONs and the diff go under /tmp/row32-probe/run-<stamp>/.
#
# Usage:  IMG=qengine:row32 bash bench/w64/row32.sh
#         IMG=... SCEN=repeat REQS=2 MAXTOK=400 WARM=1 PORT=18103 OUT=/tmp/row32-probe bash bench/w64/row32.sh
#
# IMG must be a build of this tree with the section-7 patch (docs/ROW32-PROBE.md); src/ is read-only for the probe
# author, so building it is the operator's step.

REPO=/home/aleksei/Projects/homelab/ai/qengine
AB=$REPO/bench/w64/ab.py
if [ -z "$IMG" ]; then IMG=qengine:row32; fi
if [ -z "$PORT" ]; then PORT=18103; fi
if [ -z "$OUT" ]; then OUT=/tmp/row32-probe; fi
if [ -z "$SCEN" ]; then SCEN=repeat,edit; fi
if [ -z "$REQS" ]; then REQS=2; fi
if [ -z "$MAXTOK" ]; then MAXTOK=400; fi
if [ -z "$WARM" ]; then WARM=1; fi
if [ -z "$VERIFY_BUG" ]; then VERIFY_BUG=1; fi

RUN=$OUT/run-$(date +%Y%m%d-%H%M%S)
CT31=qe-w64-row32-w31
CT32=qe-w64-row32-w32
CTNP=qe-w64-row32-w32-np

# the arm's frozen configuration: the section-9 fixture (PP 23/17, mtp-k 2, lookup on, Q=1), nothing else varies
BASE="--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0"
BASE="$BASE --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5"
LKENV="--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608"
LKENV="$LKENV --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_LK_STATS_EVERY=8"
LKENV="$LKENV --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1"
CARGS="--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0"

cleanup() { docker rm -f $CT31 $CT32 $CTNP >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
cleanup

# --- preflight ---------------------------------------------------------------------------------------------
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  echo "FATAL: image $IMG not found. Build the probe patch first (docs/ROW32-PROBE.md section 7):"
  echo "  cd $REPO && docker build -f Dockerfile -t qengine:row32 ."
  exit 2
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  echo "FATAL: port $PORT is busy (another run?): stop it or pass PORT=<free port>"
  exit 2
fi
mkdir -p "$RUN" || exit 2
echo "run dir: $RUN"
echo "image:   $IMG   port: $PORT   fixture: --warm $WARM --conc 1 --reqs $REQS --scenarios $SCEN --max-tokens $MAXTOK"

# --- one arm -----------------------------------------------------------------------------------------------
arm() {  # $1 name  $2 lmax  $3 FLASH_ROW32 (0/1)
  local nm=$1 lmax=$2 probe=$3 cdir=$OUT/corpus-$1
  rm -rf "$cdir"; mkdir -p "$cdir"
  echo "=== arm $nm: LMAX=$lmax FLASH_ROW32=$probe  $(date +%H:%M:%S)"
  python3 "$AB" --name "row32-$nm" --image "$IMG" --corpus "$cdir" --port "$PORT" --temperature 0 --keep \
    --scenarios "$SCEN" --conc 1 --reqs "$REQS" --warm "$WARM" --max-tokens "$MAXTOK" --out "$RUN" \
    --args "$CARGS" $BASE $LKENV --env FLASH_BLK_LMAX="$lmax" --env FLASH_ROW32="$probe" 2>&1 | tail -5
  docker logs "qe-w64-row32-$nm" > "$RUN/$nm.log" 2>&1
  docker rm -f "qe-w64-row32-$nm" >/dev/null 2>&1
  grep -a '\[row32\]' "$RUN/$nm.log" > "$RUN/$nm.row32"
  grep -a '\[lkstats\]' "$RUN/$nm.log" | tail -2 > "$RUN/$nm.lk"
  grep -a '\[lkdrop\]' "$RUN/$nm.log" | tail -1 >> "$RUN/$nm.lk"
  if [ ! -s "$RUN/row32-$nm.json" ]; then echo "    WARNING: no $nm.json - the arm failed, see $RUN/$nm.log"; fi
  echo "    [row32] lines: $(wc -l < "$RUN/$nm.row32")   [lkstats]: $(grep -a 'accept_rate' "$RUN/$nm.lk" | tail -1)"
}

arm w31 31 1
arm w32 32 1

echo
echo "=== side-by-side diff of the two [row32] streams (differing lines only, first 60)"
diff -y -W 210 --suppress-common-lines "$RUN/w31.row32" "$RUN/w32.row32" | head -60
echo
echo "=== [lkstats] and [lkdrop]"
echo "--- w31"; cat "$RUN/w31.lk"
echo "--- w32"; cat "$RUN/w32.lk"
echo
echo "=== verdict (decision table, docs/ROW32-PROBE.md section 4)"

python3 - "$RUN" <<'PY'
import json, os, re, sys

run = sys.argv[1]
KEY = re.compile(r'([A-Za-z_][A-Za-z0-9_.]*)=("(?:[^"]*)"|\S+)')

def parse(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for ln in open(path, errors='replace'):
        if not ln.startswith('[row32]'):
            continue
        parts = ln.rstrip().split(' ', 2)
        if len(parts) < 3:
            continue
        d = {'kind': parts[1]}
        for k, v in KEY.findall(parts[2]):
            d[k] = v.strip('"')
        rows.append(d)
    return rows

def iv(d, k, dv=-1):
    try:
        return int(d.get(k, dv))
    except (TypeError, ValueError):
        return dv

def by(rows, kind, keys):
    out = {}
    for r in rows:
        if r['kind'] == kind:
            out[tuple(iv(r, k) for k in keys)] = r
    return out

A = parse(os.path.join(run, 'w31.row32'))
B = parse(os.path.join(run, 'w32.row32'))
if not A or not B:
    print('NO [row32] LINES: the image has no FLASH_ROW32 patch, or an arm failed (see %s/*.log)' % run)
    sys.exit(2)

planA, planB = by(A, 'plan', ['step']), by(B, 'plan', ['step'])
drA, drB = by(A, 'draft', ['step', 'seg']), by(B, 'draft', ['step', 'seg'])
segB = by(B, 'seg', ['step', 'seg'])
metaB = by(B, 'meta', ['step', 't'])
pickA, pickB = by(A, 'pick', ['step', 't']), by(B, 'pick', ['step', 't'])
stopA, stopB = by(A, 'stop', ['step', 'seg']), by(B, 'stop', ['step', 'seg'])

step0 = None
for st in sorted(planB):
    if iv(planB[st], 'm') >= 33:
        step0 = iv(planB[st], 'step')  # (by() keys are tuples: take the plain step number back)
        break
if step0 is None:
    print('(0) NO 33-ROW STEP in arm B: LMAX=32 never planned 33 rows, so nothing is localized.')
    print('    arm B plans (step:m): ' + ', '.join('%d:%d' % (s[0], iv(planB[s], 'm')) for s in sorted(planB)[:12]))
    print('    check: FLASH_BLK_LMAX=32 and FLASH_BLK_HI=12 in $RUN/w32.log, the repeat scenario, c=1 (nrun=1).')
    sys.exit(3)

a0, b0 = planA.get((step0,), {}), planB[(step0,)]
va, vb = drA.get((step0, 0), {}), drB.get((step0, 0))
key40 = 'v28..40'
vA = [int(x) for x in va[key40].split()] if key40 in va else []
vB = [int(x) for x in vb[key40].split()] if vb and key40 in vb else []
argA31 = iv(pickA.get((step0, 31), {}), 'argmax')
same_rows = all(iv(pickA.get((step0, t), {}), 'argmax') == iv(pickB.get((step0, t), {}), 'argmax')
                for t in (28, 29, 30, 31))
prefix_ok = len(vA) >= 4 and len(vB) >= 5 and vA[:4] == vB[:4]
v32 = vB[4] if len(vB) >= 5 else -1
m32, stp = metaB.get((step0, 32), {}), stopB.get((step0, 0), {})
fields = []
if m32:
    if iv(m32, 'rpos') != iv(m32, 'exp_rpos'):   fields.append('POS')
    if iv(m32, 'rbase') != iv(m32, 'exp_rbase'): fields.append('BASE')
    if iv(m32, 'rslot') != iv(m32, 'exp_slot'):  fields.append('SLOT')
    if iv(m32, 'bvt') != iv(m32, 'exp_bvt'):     fields.append('TOKEN')
dev_a, host_a, fb = iv(stp, 'dev_a'), iv(stp, 'host_a', -99), iv(stp, 'first_bad')
drift = [s for s in sorted(segB) if s[0] == step0 and iv(segB[s], 'svp') != iv(segB[s], 'svpos')]
# (vi) dead suffix: this plan ran past the drafts the previous step's pick wrote (blk_next is the match it found)
prevblk = iv(stopB.get((step0 - 1, 0), {}), 'blk_next', -1)
dead = prevblk >= 0 and iv(b0, 'rows') - 1 > prevblk

print('S = first 33-row step of arm B: step %d' % step0)
print('  A: m=%s lims=%s   B: m=%s lims=%s' % (a0.get('m'), a0.get('lims'), b0.get('m'), b0.get('lims')))
print('  drafts   A v28..31=%s  B v28..32=%s  prefix_ok=%d' % (vA[:4], vB[:5], prefix_ok))
print('  rows 28..31 argmax equal across arms: %d' % same_rows)
print('  the 32nd draft: B v32=%d ; A argmax(t=31)=%d -> draft_ok=%d' % (v32, argA31, v32 == argA31))
if m32:
    print('  meta t=32  ok=%s  rpos=%s(exp %s)  rbase=%s(exp %s)  rslot=%s(exp %s)  bvt=%s(exp %s)'
          % (m32.get('ok'), m32.get('rpos'), m32.get('exp_rpos'), m32.get('rbase'), m32.get('exp_rbase'),
             m32.get('rslot'), m32.get('exp_slot'), m32.get('bvt'), m32.get('exp_bvt')))
else:
    print('  meta t=32: NO LINE (arm B has no row 32: m<33)')
if stp:
    print('  accept     dev_a=%s dev_cnt=%s host_a=%s first_bad=%s lim=%s bacc=%s blk_next=%s'
          % (stp.get('dev_a'), stp.get('dev_cnt'), stp.get('host_a'), stp.get('first_bad'), stp.get('lim'),
             stp.get('bacc'), stp.get('blk_next')))
p32 = pickB.get((step0, 32), {})
if p32:
    print('  pick t=32  in=%s argmax=%s next=%s fresh=%s'
          % (p32.get('in'), p32.get('argmax'), p32.get('next'), p32.get('fresh')))
print('  plan over-run: rows-1=%d vs the previous step blk_next=%d -> dead_suffix=%d'
      % (iv(b0, 'rows') - 1, prevblk, dead))
if drift:
    print('  position counter drift on seg %s: svp != svpos' % [s[1] for s in drift])

m_ok = bool(m32) and iv(m32, 'ok') == 1 and not fields
if iv(b0, 'm') < 33 or iv(a0, 'm') != 32 or str(a0.get('lims')) != '31':
    v = '(0) arms not as expected (A must be m=32/lim=31, B m=33/lim=32) - see the plan lines'
elif not prefix_ok:
    v = "(i') DRAFT SHIFT: B's drafts 28..31 are not A's (pick index arithmetic at L == lmax == 32)"
elif fields:
    v = '(%s) WRONG %s at row 32 - metadata, not compute' % ('ii' if 'POS' in fields else 'iii', '/'.join(fields))
elif not same_rows:
    v = '(v) COMPUTE: rows 0..31 already differ between the arms; the m=33 row set is computed differently'
elif dev_a != host_a:
    v = '(iv) ACCEPT COMPARISON: printed match lines and the device count disagree (dev_a=%d host_a=%d)' % (dev_a, host_a)
elif dead and v32 != argA31:
    v = '(vi) DEAD SUFFIX: the 33-row plan ran past the drafts (rows-1=%d > blk_next=%d): v32 is a stale word; accept drops, text can stay right' % (iv(b0, 'rows') - 1, prevblk)
elif v32 != argA31:
    v = '(i) WRONG TOKEN: the 32nd draft %d is not the healthy arm next token %d (draft supply)' % (v32, argA31)
elif fb == 31:
    v = "(v) COMPUTE: draft right, row 31's argmax changed at m=33 (first_bad=31)"
elif fb < 0 and dev_a >= 32:
    v = ('(v) COMPUTE via row 32 itself: the step accepted fully and the draft is right, so the wrong text is row 32\'s own'
         ' output - the (v) signature of the HC ladder; run Tier 2a.0 (the NT_LAUNCH build) next')
else:
    v = '(?) inconsistent: dev_a=%d host_a=%d first_bad=%d' % (dev_a, host_a, fb)
print()
print('VERDICT: ' + v)

def texts(name):
    p = os.path.join(run, 'row32-' + name + '.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    out = []
    for g in d.get('groups', []):
        for r in g.get('requests', []):
            out.append((g.get('scenario'), r.get('text') or ''))
    return out

ta, tb = texts('w31'), texts('w32')
same = ta is not None and tb is not None and len(ta) == len(tb) and all(x[1] == y[1] for x, y in zip(ta, tb))
print()
print('=== reply text, arm A vs arm B')
if ta is None or tb is None:
    print('  no JSON (an arm failed)')
else:
    for i, (x, y) in enumerate(zip(ta, tb)):
        if x[1] == y[1]:
            print('  %-6s #%d identical (%d chars)' % (x[0], i, len(x[1])))
        else:
            n = 0
            while n < min(len(x[1]), len(y[1])) and x[1][n] == y[1][n]:
                n += 1
            print('  %-6s #%d DIFFERENT at char %d: A ...%r  B ...%r'
                  % (x[0], i, n, x[1][max(0, n - 12):n + 12], y[1][max(0, n - 12):n + 12]))
    print('  TEXT_SAME=%d' % (1 if same else 0))
# exit 3 when the replies did not diverge: that is when the no-probe arm (VERIFY_BUG) is worth its time
sys.exit(3 if same else 0)
PY
rc=$?

if [ "$rc" = "3" ] && [ "$VERIFY_BUG" = "1" ]; then
  echo
  echo "=== the probed arms did not diverge: re-running arm B with FLASH_ROW32=0 to see whether the probe hides it"
  arm w32-np 32 0
  python3 - "$RUN" <<'PY2'
import json, os, sys
run = sys.argv[1]
def texts(name):
    p = os.path.join(run, 'row32-' + name + '.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return [(g.get('scenario'), r.get('text') or '') for g in d.get('groups', []) for r in g.get('requests', [])]
a, b = texts('w31'), texts('w32-np')
if a is None or b is None:
    print('  no JSON from the no-probe arm (it failed)')
    sys.exit(0)
same = len(a) == len(b) and all(x[1] == y[1] for x, y in zip(a, b))
print('  no-probe arm B vs arm A: TEXT_SAME=%d' % (1 if same else 0))
print('  TEXT_SAME=1 -> the bug needs the probe off to show: the probe is not the cause, the build is not the buggy one,'
      'or the fixture/plan never reached 33 rows (see the plan lines above).')
print('  TEXT_SAME=0 -> the probe hides the bug: it is a race; re-run with FLASH_BLK_LMAX=32 FLASH_ROW32=0 and'
      ' bisect by dropping individual probes.')
PY2
fi

echo
echo "=== [lkstats] rows/step and accept_rate, both arms"
grep -a -o 'steps=[0-9]* lookup_share=[0-9.]* offered=[0-9]* accepted=[0-9]* accept_rate=[0-9.]* rows/step=[0-9.]*' "$RUN/w31.lk" | sed 's/^/  w31  /'
grep -a -o 'steps=[0-9]* lookup_share=[0-9.]* offered=[0-9]* accepted=[0-9]* accept_rate=[0-9.]* rows/step=[0-9.]*' "$RUN/w32.lk" | sed 's/^/  w32  /'
echo
echo "evidence: $RUN"
echo "  w31.row32 w32.row32  the probed lines     w31.log w32.log  full docker logs"
echo "  w31.json  w32.json    replies and tok/s    w31.lk  w32.lk    [lkstats]/[lkdrop]"
echo "DONE"
