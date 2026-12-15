#!/bin/bash
# bench/w64/upstream_gap.sh - the confirming measurement for docs/UPSTREAM-LOOKUP-GAP.md (R1 + R2).
#
# No file of the shared worktree is written: it is only read (git cat-file/archive/show, no checkout, no worktree
# add, no index write). The only writes are /tmp/up-fix, /tmp/up-dbg, /tmp/up-gap (logs, results, corpus) and the
# two docker images.
#
#   1. git archive <BASE_COMMIT> -> /tmp/up-fix and /tmp/up-dbg (fresh copies, no .git).
#   2. /tmp/up-fix/src/flash/flash_pp.cpp gets the row/limit budget of the step from the caller's plan
#      (UP_PATCH_MODE, see below); BOTH copies get the FLASH_UP_DBG=1 print in bg_task (the R2 diagnostic:
#      step, rows, lim, blk, tokens out). Edits are idempotent and stop with the anchor line if the expected text
#      is missing; the patch diff against the archive is printed and kept.
#   3. docker build qengine:up-fix (patched) and qengine:up-dbg (pristine + print),
#      --build-arg VISION=0 --build-arg CUDA_ARCHS=86.
#   4. the arm of bench/w64/results/230-up_lk16.json (matrix0a.sh: PP 23/17, lookup on, FLASH_BLK_LMAX=16,
#      corpus, c=1, 400 tokens, greedy, edit) on both images through bench/w64/ab.py, port 18085, corpus in /tmp.
#   5. per arm: the [chat]/SpecDecoding lines, the [updbg] rows per step, the lkstats rows/step; then the table.
#
# The fix is lkb::seg_rows of the merge (68e7021: src/lk_budget.h:114, called at src/flash/flash_pp.cpp:1158):
# rows = min(plan, min(MAXP, rem + 1)), lim = rows - 1. The release (df5f18d) takes the rows as
# min(plan, min(MAXP, b.lim + 1)) (flash_pp.cpp:1139) with b.lim reset to k after every step (:1231), and
# k_accept_b takes min(rows - 1, lim) drafts (flash_batch.cuh:325), so the 1 + lmax plan lives one step and every
# other step is k + 1 = 3 rows. UP_PATCH_MODE picks what the fix image does:
#   segrows (default) - rows AND the accept limit from the plan (seg_rows inlined): what 68e7021 does;
#   rows              - only the b.lim + 1 clamp dropped (the literal R1 patch): the accept limit still follows
#                       b.lim, so k_accept_b still takes at most k drafts - this arm isolates the rows half.
#
# Knobs: REPO (/home/aleksei/Projects/homelab/ai/qengine), BASE_COMMIT (df5f18d), IMG_FIX (qengine:up-fix), IMG_DBG (qengine:up-dbg),
#        PORT (18085), SCEN (edit), REQS (2), MAXTOK (400), UP_PATCH_MODE (segrows|rows), UP_SKIP_BUILD=1
#        (reuse the images), UP_PATCH_ONLY=1 (stop after the patch + diff: no build, no GPU).
# Needs: docker, both cards for the arms, python3 with requests (bench/w64/ab.py), git. Safe to run twice: the
#        copies are re-extracted, the run dirs are recreated, the containers are removed on entry and by the trap.

set -euo pipefail

REPO=${REPO:-/home/aleksei/Projects/homelab/ai/qengine}
BASE_COMMIT=${BASE_COMMIT:-df5f18d}
FIX_SRC=${FIX_SRC:-/tmp/up-fix}
DBG_SRC=${DBG_SRC:-/tmp/up-dbg}
WORK=${WORK:-/tmp/up-gap}
IMG_FIX=${IMG_FIX:-qengine:up-fix}
IMG_DBG=${IMG_DBG:-qengine:up-dbg}
PORT=${PORT:-18085}
MODE=${UP_PATCH_MODE:-segrows}
SCEN=${SCEN:-edit}
REQS=${REQS:-2}
MAXTOK=${MAXTOK:-400}
PATCH_ONLY=${UP_PATCH_ONLY:-0}
SKIP_BUILD=${UP_SKIP_BUILD:-0}

AB=$REPO/bench/w64/ab.py
C_DBG=qe-w64-up_gap_dbg
C_FIX=qe-w64-up_gap_fix

# the env of the 230-up_lk16 arm (bench/w64/matrix0a.sh BASE + LK) plus the R2 print
ARM_BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
          --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
ARM_LK=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8
        --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1
        --env FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_LMAX=16 --env FLASH_BLK_HI=12)

log() { echo "[up-gap $(date +%H:%M:%S)] $*"; }
die() { echo "[up-gap] FATAL: $*" >&2; exit 1; }
cleanup() { docker rm -f "$C_DBG" "$C_FIX" >/dev/null 2>&1 || true; }
trap cleanup EXIT

# ------------------------------------------------------------------ the two edits of src/flash/flash_pp.cpp
# $1 = file, $2 = segrows|rows|none (none: the diagnostic only, the pristine row budget)
patch_copy() {
    python3 - "$1" "$2" <<'PY'
import re
import sys

path, mode = sys.argv[1], sys.argv[2]
src = open(path, encoding='utf-8').read()

A_DECL = r'''void PpEngine::bg_task(int s, int gi) {
    const int N = nstage();
    BgGroup& g = bg_[gi];
'''
R_DECL = A_DECL + r'''    // [up-gap] diag: FLASH_UP_DBG=1 prints one line per slot per batched step (the rows and the accept limit the
    // step ran with, its lookup match, the tokens it emitted); unset: no output, no other change
    static const int up_dbg = env_int("FLASH_UP_DBG", 0);
'''

A_STEP = r'''        std::lock_guard<std::mutex> lk(bmu_);
        bst_.steps++;
        for (int i = 0, off = 0; i < n; i++) {
'''
R_STEP = r'''        std::lock_guard<std::mutex> lk(bmu_);
        bst_.steps++;
        if (up_dbg)  // [up-gap] diag: the row budget this step actually ran with
            for (int i = 0; i < n; i++)
                fprintf(stderr, "[updbg] step=%lld slot=%d rows=%d lim=%d blk=%d c=%d\n",
                        (long long)bst_.steps, sl[i], g.currows[i], g.curlim[i], blks[i], g.cnt[i]);
        for (int i = 0, off = 0; i < n; i++) {
'''

A_ROWS = r'''                g.curlim.push_back(b.lim);
                const int r0 = b.rows > 0 ? b.rows : bk_ + 1;
                g.currows.push_back(std::max(std::min(r0, std::min(MAXP, b.lim + 1)), bk_ + 1));
'''

R_SEGROWS = r'''                // [up-gap] mode=segrows: the rows AND the accept limit of the step come from the caller's plan
                // (lkb::seg_rows of 68e7021, inlined: the release's src/lk_budget.h has cap/fit but no seg_rows), not
                // from b.lim, which the release resets to k after every step. k_accept_b takes min(rows - 1, lim)
                // drafts, so the release's plan lived one step and every other step was k + 1 rows.
                const int r0 = b.rows > 0 ? b.rows : bk_ + 1;
                const int remcap = b.rem > 0 ? b.rem - 1 : (1 << 20);
                const int cr = std::max(std::min(r0, std::min(MAXP, remcap + 1)), bk_ + 1);
                g.currows.push_back(cr);
                g.curlim.push_back(std::min(cr - 1, remcap));
'''

R_ROWS = r'''                // [up-gap] mode=rows: the b.lim + 1 clamp dropped from the row count (the literal R1 patch: the
                // rows follow the plan, the accept limit still follows b.lim, which the release resets to k)
                g.curlim.push_back(b.lim);
                const int r0 = b.rows > 0 ? b.rows : bk_ + 1;
                g.currows.push_back(std::max(std::min(r0, MAXP), bk_ + 1));
'''

def must_sub(text, anchor, repl, what):
    n = text.count(anchor)
    if n != 1:
        sys.exit('patcher: %s: the %s anchor matches %d times, expected exactly 1' % (path, what, n))
    return text.replace(anchor, repl, 1)

m = re.search(r'// \[up-gap\] mode=([a-z]+)', src)
if m and m.group(1) != mode:
    sys.exit('patcher: %s already carries mode=%s, asked for %s: refresh the copy' % (path, m.group(1), mode))

applied = []
if '// [up-gap] diag' not in src:
    src = must_sub(src, A_DECL, R_DECL, 'bg_task declaration')
    src = must_sub(src, A_STEP, R_STEP, 'bst_.steps block')
    applied.append('diag')
if mode in ('segrows', 'rows'):
    if '// [up-gap] mode=' not in src:
        if mode == 'segrows':
            src = must_sub(src, A_ROWS, R_SEGROWS, 'row/limit budget')
        else:
            src = must_sub(src, A_ROWS, R_ROWS, 'b.lim + 1 clamp')
        applied.append('mode=' + mode)
elif mode != 'none':
    sys.exit('patcher: unknown mode %r (segrows|rows|none)' % mode)

open(path, 'w', encoding='utf-8').write(src)
print('patcher: %s: %s' % (path, ', '.join(applied) if applied else 'already patched, nothing to do'))
PY
}

# ------------------------------------------------------------------ steps
preflight() {
    command -v docker >/dev/null || die 'docker not found'
    command -v python3 >/dev/null || die 'python3 not found'
    python3 -c 'import requests' 2>/dev/null || die 'python3 has no requests (bench/w64/ab.py needs it)'
    [ -f "$AB" ] || die "no $AB"
    git -C "$REPO" cat-file -e "$BASE_COMMIT^{commit}" 2>/dev/null || die "commit $BASE_COMMIT is not in $REPO"
    case "$MODE" in segrows|rows) : ;; *) die "UP_PATCH_MODE must be segrows or rows, got $MODE" ;; esac
    mkdir -p "$WORK/logs" "$WORK/results" "$WORK/corpus"
    if command -v ss >/dev/null; then
        if ss -ltn 2>/dev/null | grep -q ":$PORT "; then die "port $PORT is already in use"; fi
    else
        log 'ss not found: the port check is skipped'
    fi
    local others
    others=$(docker ps --format '{{.Names}}' | grep -i qengine || true)
    if [ -n "$others" ]; then log "WARNING: qengine containers already running: $others"; fi
    log "repo $REPO at $(git -C "$REPO" rev-parse --short HEAD) (read only), base $BASE_COMMIT, mode $MODE"
    log "images: fix=$IMG_FIX dbg=$IMG_DBG, port $PORT, arm: $SCEN c=1 reqs=$REQS max_tokens=$MAXTOK"
    df -h / /tmp | sed 's/^/    /'
}

extract() {  # $1 commit, $2 dest
    log "git archive $1 -> $2 (the worktree is not touched)"
    rm -rf "$2"
    mkdir -p "$2"
    git -C "$REPO" archive "$1" | tar -x -C "$2"
    [ -f "$2/src/flash/flash_pp.cpp" ] || die "no src/flash/flash_pp.cpp in $2"
}

prepare() {
    extract "$BASE_COMMIT" "$FIX_SRC"
    extract "$BASE_COMMIT" "$DBG_SRC"
    log "patch: $FIX_SRC mode=$MODE, both copies the FLASH_UP_DBG print"
    patch_copy "$FIX_SRC/src/flash/flash_pp.cpp" "$MODE"
    patch_copy "$DBG_SRC/src/flash/flash_pp.cpp" none
    local f
    for f in "$FIX_SRC" "$DBG_SRC"; do
        grep -q 'updbg' "$f/src/flash/flash_pp.cpp" || die "the [updbg] print did not land in $f"
    done
    if grep -q 'b.lim + 1' "$FIX_SRC/src/flash/flash_pp.cpp"; then
        die "the b.lim + 1 clamp is still in $FIX_SRC"
    fi
    grep -q 'b.lim + 1' "$DBG_SRC/src/flash/flash_pp.cpp" || die "the pristine copy lost the b.lim + 1 clamp"
    if [ "$MODE" = segrows ]; then
        grep -q 'g.currows.push_back(cr);' "$FIX_SRC/src/flash/flash_pp.cpp" || die 'the seg_rows row count did not land'
        grep -q 'g.curlim.push_back(std::min(cr - 1, remcap));' "$FIX_SRC/src/flash/flash_pp.cpp" || die 'the seg_rows limit did not land'
    else
        grep -q 'g.currows.push_back(std::max(std::min(r0, MAXP), bk_ + 1));' "$FIX_SRC/src/flash/flash_pp.cpp" || die 'the rows-only patch did not land'
    fi
    for f in "$FIX_SRC" "$DBG_SRC"; do
        local name d
        name=$(basename "$f")
        d=$WORK/logs/patch_$name.diff
        diff -u <(git -C "$REPO" show "$BASE_COMMIT:src/flash/flash_pp.cpp") "$f/src/flash/flash_pp.cpp" > "$d" || true
        log "--- $d"
        sed 's/^/    /' "$d"
    done
    log 'patch ok'
}

build_image() {  # $1 tag, $2 context, $3 label
    if [ "$SKIP_BUILD" = 1 ]; then
        docker image inspect "$1" >/dev/null 2>&1 || die "UP_SKIP_BUILD=1 but $1 does not exist"
        log "skip build (UP_SKIP_BUILD=1): $1"
        return 0
    fi
    log "docker build -t $1 --build-arg VISION=0 --build-arg CUDA_ARCHS=86 --build-arg REVISION=$BASE_COMMIT-$3 $2"
    if ! docker build -t "$1" --build-arg VISION=0 --build-arg CUDA_ARCHS=86 \
            --build-arg "REVISION=$BASE_COMMIT-$3" "$2" > "$WORK/logs/build_$3.log" 2>&1; then
        tail -40 "$WORK/logs/build_$3.log" || true
        die "docker build $1 failed (full log $WORK/logs/build_$3.log)"
    fi
    log "built $1 ($(docker image inspect -f '{{.Id}}' "$1" | cut -c8-19))"
}

run_arm() {  # $1 dbg|fix, $2 image
    local arm=$1 img=$2 cname=qe-w64-up_gap_$1
    local cdir=$WORK/corpus/$1 alog=$WORK/logs/$1.ab.log clog=$WORK/logs/$1.container.log
    rm -rf "$cdir"
    mkdir -p "$cdir"
    docker rm -f "$cname" >/dev/null 2>&1 || true
    log "arm $arm: $img, port $PORT, corpus $cdir"
    if ! python3 "$AB" --name "up_gap_$arm" --image "$img" --corpus "$cdir" --out "$WORK/results" \
            --port "$PORT" --scenarios "$SCEN" --conc 1 --reqs "$REQS" --max-tokens "$MAXTOK" \
            --temperature 0 --keep "${ARM_BASE[@]}" "${ARM_LK[@]}" --env FLASH_UP_DBG=1 > "$alog" 2>&1; then
        tail -25 "$alog" || true
        docker logs "$cname" 2>&1 | tail -25 || true
        die "arm $arm failed (log $alog)"
    fi
    docker logs "$cname" > "$clog" 2>&1 || true
    docker rm -f "$cname" >/dev/null 2>&1 || true
    log "arm $arm done: $(wc -l < "$clog") container log lines, results $WORK/results/up_gap_$arm.json"
}

detail_arm() {  # $1 arm, $2 image, $3 json, $4 container log, $5 tsv out
    python3 - "$1" "$2" "$3" "$4" "$5" "$MAXTOK" <<'PY'
import json
import sys

arm, image, jpath, lpath, tsv, maxtok = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
rec = json.load(open(jpath))
groups = rec.get('groups') or []
toks = [r.get('tok_s') for r in ((groups[0].get('requests') if groups else None) or [])]
lines = open(lpath, errors='replace').read().splitlines()

specs = []
cur = None
for ln in lines:
    if ln.startswith('[chat] slot ') and ' gen ' in ln and ' @ ' in ln and ' prompt ' in ln:
        p = ln.split()
        cur = {'prompt': int(p[4]), 'gen': int(ln.split(' gen ')[1].split(' @ ')[0]),
               'srv_tok_s': float(ln.split(' @ ')[1].split()[0])}
        continue
    if 'SpecDecoding metrics: Mean acceptance length:' in ln and 'steps)' in ln and cur is not None:
        cur['mean_acc'] = float(ln.split('Mean acceptance length:')[1].split(',')[0])
        lp = ln.split('lookup ')[1].split(')')[0]
        pair = lp.split(',')[0].split('/')
        cur['lookup'] = (int(pair[0]), int(pair[1]))
        cur['steps'] = int(lp.split(',')[1].split()[0])
        mp = ln.split('MTP ')[1].split(',')[0].split('/')
        cur['mtp'] = (int(mp[0]), int(mp[1]))
        cur['spec_line'] = ln.strip()
        specs.append(cur)
        cur = None

steps = []
for ln in lines:
    if not ln.startswith('[updbg] step='):
        continue
    d = dict(kv.split('=', 1) for kv in ln.split()[1:] if '=' in kv)
    steps.append((int(d['step']), int(d['slot']), int(d['rows']), int(d['lim']), int(d['blk']), int(d['c'])))

def hist(idx, top):
    cnt = {}
    for s in steps:
        cnt[s[idx]] = cnt.get(s[idx], 0) + 1
    return ', '.join('%dx%d' % (v, k) for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:top])

mean_rows = sum(s[2] for s in steps) / float(len(steps)) if steps else 0.0
mean_c = sum(s[5] for s in steps) / float(len(steps)) if steps else 0.0
top_rows = hist(2, 3)
top_lim = hist(3, 2)
seq = ','.join(str(s[2]) for s in steps[:24])

lk = []
for ln in lines:
    if ln.startswith('[lkstats]') and 'rows/step=' in ln:
        lk.append(float(ln.split('rows/step=')[1].split()[0]))
lk_tail = ' '.join('%.2f' % v for v in lk[-6:])

meas = [s for s in specs if s['gen'] == maxtok]
if not meas:
    meas = specs[-2:]

def spec_short(s):
    return 'acc %.2f, lookup %d/%d, %d steps' % (s['mean_acc'], s['lookup'][0], s['lookup'][1], s['steps'])

print('--- arm %s  image %s' % (arm, image))
print('    tok/s (bench/w64/ab.py, edit c=1, %d requests): %s' % (
    len(toks), ' | '.join('%.2f' % t for t in toks if t is not None)))
if meas:
    for s in meas:
        print('    SpecDecoding gen=%d: %s (server %.2f tok/s, prompt %d)' % (
            s['gen'], spec_short(s), s['srv_tok_s'], s['prompt']))
    print('    SpecDecoding line: %s' % meas[-1]['spec_line'])
else:
    print('    SpecDecoding: no line matched the measured requests')
if steps:
    print('    [updbg] %d steps: rows/step mean %.2f (hist %s, steps x rows), lim (%s), tokens/step %.2f' % (
        len(steps), mean_rows, top_rows, top_lim, mean_c))
    print('             first rows (per step): %s' % seq)
else:
    print('    [updbg] no lines: was FLASH_UP_DBG=1 passed?')
print('    [lkstats] rows/step tail: %s' % (lk_tail or 'n/a'))
s_first = spec_short(meas[0]) if len(meas) > 0 else 'n/a'
s_last = spec_short(meas[-1]) if len(meas) > 0 else 'n/a'
tok1 = '%.2f' % toks[0] if len(toks) > 0 and toks[0] is not None else '0.00'
tok2 = '%.2f' % toks[1] if len(toks) > 1 and toks[1] is not None else '0.00'
open(tsv, 'w').write('|'.join([arm, image, '%.2f' % mean_rows, top_rows, top_lim, tok1, tok2,
                               s_first, s_last, lk_tail or 'n/a']) + chr(10))
PY
}

final_table() {  # $1 tsv dbg, $2 tsv fix
    python3 - "$1" "$2" "$IMG_DBG" "$IMG_FIX" "$MODE" <<'PY'
import sys

def load(p):
    for ln in open(p):
        if ln.strip():
            return ln.rstrip(chr(10)).split('|')
    sys.exit('final_table: %s is empty' % p)

a, b = load(sys.argv[1]), load(sys.argv[2])
img_dbg, img_fix, mode = sys.argv[3], sys.argv[4], sys.argv[5]
REF_UP, REF_MIG = 323.71, 684.81

print('')
print('=============================== final table ===============================')
print('%-16s %-30s %-26s %13s %15s' % ('build', 'what', 'rows/step', 'tok/s (edit)', 'tok/s (repeat)'))
for r, what in ((a, 'df5f18d + FLASH_UP_DBG print'), (b, 'df5f18d + mode=' + mode)):
    print('%-16s %-30s %-26s %13s %15s' % (r[1], what, '%.2f (%s)' % (float(r[2]), r[3]), r[5], r[6]))
print('rows/step: mean over the [updbg] steps of the whole arm (histogram: steps x rows; 1x17 = one step of 17 rows)')
print('reference: 230-up_lk16 = %.2f tok/s, 230-mig_lk16 = %.2f tok/s (edit, c=1, bench/w64/results/*.json)' % (REF_UP, REF_MIG))
dbg_tok, fix_tok = float(a[5]), float(b[5])
if dbg_tok:
    print('control  : up-dbg %.2f vs 230-up_lk16 %.2f -> %+.1f%% (the arm reproduces the release)' % (dbg_tok, REF_UP, 100.0 * (dbg_tok - REF_UP) / REF_UP))
if fix_tok:
    print('fix      : up-fix %.2f vs 230-mig_lk16 %.2f -> %+.1f%%' % (fix_tok, REF_MIG, 100.0 * (fix_tok - REF_MIG) / REF_MIG))
print('lookup   : up-dbg "%s" | up-fix "%s"' % (a[8], b[8]))
if float(b[2]) >= 15.0 and fix_tok >= 0.85 * REF_MIG:
    print('VERDICT  : R1 confirmed - the row/limit budget was the gap (rows/step %.2f, tok/s %.2f)' % (float(b[2]), fix_tok))
else:
    print('VERDICT  : R1 not confirmed by this run (rows/step %s, tok/s %s) - read the [updbg] rows above' % (b[2], b[5]))
PY
}

# ------------------------------------------------------------------ main
preflight
prepare
if [ "$PATCH_ONLY" = 1 ]; then
    log 'UP_PATCH_ONLY=1: the patch is applied and diffed, no build and no GPU run'
    log "copies: $FIX_SRC ($MODE), $DBG_SRC (pristine + print)"
    echo UP_GAP_DONE
    exit 0
fi
build_image "$IMG_FIX" "$FIX_SRC" fix
build_image "$IMG_DBG" "$DBG_SRC" dbg
run_arm dbg "$IMG_DBG"
detail_arm dbg "$IMG_DBG" "$WORK/results/up_gap_dbg.json" "$WORK/logs/dbg.container.log" "$WORK/arm_dbg.psv"
run_arm fix "$IMG_FIX"
detail_arm fix "$IMG_FIX" "$WORK/results/up_gap_fix.json" "$WORK/logs/fix.container.log" "$WORK/arm_fix.psv"
final_table "$WORK/arm_dbg.psv" "$WORK/arm_fix.psv"
log "done: logs $WORK/logs, results $WORK/results, patch diffs $WORK/logs/patch_*.diff"
echo UP_GAP_DONE
