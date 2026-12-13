# ROW32-PROBE - one-run localization of the row-32 fault

Status: **plan only**. `src/` is untouched by this document: it is a patch plan of 5 hunks in 2 files, and
`bench/w64/row32.sh` runs the two arms with it. Tree: `493de3d` (VERSION 2.3.0); anchors are the worktree's
current lines - `flash.h`, `flash_batch.cuh`, `flash_capi.cpp`, `flash_pp.cpp`, `lk_budget.h` are unmodified there,
while `flash.cu` is being edited by another agent, so that one reference is given by symbol, not by line.
Refs: `docs/WIDE64.md` section 9 (the measured boundary), `docs/SM86-PROFILE.md` (step cost), `src/flash/*`.

---

## 0. TL;DR

* The boundary is **32 verify rows correct, 33 wrong**; the first row that does not exist at 32 rows is index **32**.
* The probe set is **five host-side reads** of arrays the kernels already use (`svt_` before the step;
  `rpos_/rbase_/rslot_/bvt_/otok_` after it) plus a **host recomputation of the accept predicate**, gated by one env
  var `FLASH_ROW32=1`. No kernel is touched, so the launch geometry and the numerics of the buggy build are unchanged
  (a kernel `printf` would neither replay inside a CUDA graph nor leave the step alone).
* The decisive trick: arm A (LMAX=31, 32 rows) computes **the token that follows draft 31** and emits it; arm B
  (LMAX=32) verifies exactly that token as its 32nd draft. So `B.v[32] == A.argmax(row 31)` is a free ground truth.
* `bench/w64/row32.sh` runs both arms on the warm fixture, greps the new lines, prints a side-by-side diff and the
  decision-table verdict.

---

## 1. The fault, as measured

`docs/WIDE64.md` section 9, one image (`qengine:w64-ema`), PP 23/17, c=1, `--mtp-k 2`, `FLASH_BLK_Q=1`, warm arm,
2 requests x 400 tokens, only `FLASH_BLK_LMAX` differs:

| plan | rows | repeat tok/s | accept_rate (lkstats) | rows/step | parity vs W16 |
|---|---|---|---|---|---|
| W31 | 32 | 1102.8 | 1.000 (217/217) | 28.38 | 4/4 identical |
| W32 | 33 | 569.0 | 0.466 (34/73) | 11.38 | 0/4 different (text wrong) |

Established in section 9 and not re-litigated here:

* the audit fix `k_bmeta<<<1, MAXM>>>` (`src/flash/flash_batch.cuh:773`) is what made row 32 real - with the old
  32-thread launch row 32 got no `rpos/rbase/rslot/bvt` and was never verified (hence accept 31/32 = 0.9688);
* snapshot `5ccad1a` + only that launch change = 563.9 tok/s, accept 0.286: the fix did not slow the path, it
  switched on a row that was always computed wrongly;
* `rows/step = 11.38` in the broken arm is a *consequence*, not the plan: after the first bad 33-row step the
  emitted tokens no longer match the corpus, the lookup matches shorten, and the plan collapses toward k+1.

Open question this document answers: **which of the things below happens at row 32** (the probe set separates them
in one run; the decision table is section 4).

| # | hypothesis | one-line meaning |
|---|---|---|
| i | wrong token | the 32nd draft (the token row 32 verifies) is not the token that follows draft 31 |
| ii | wrong position | row 32's `rpos` is not `svp + 32` (RoPE / KV write at the wrong key) |
| iii | wrong KV slot/base | row 32's `rbase`/`rslot` are not the slot's region (the row writes into a foreign region) |
| iv | wrong accept comparison | the arrays say row 31's comparison matched, the device's count says it did not |
| v | compute (none of the above) | metadata and drafts are right, yet the m=33 row set is computed differently |
| vi | dead suffix | the 33-row plan outran the drafts: the last row verifies a word no writer of this step wrote |

Two parallel read-only audits (written while this plan was being made) already name a candidate each; the probe is what
decides between them in one run, and neither is assumed here:

* **`docs/ROW32-BUG.md` / `docs/ROW32-ATTN.md`: the hyper-connection ladder.** `NT_LAUNCH` (`src/flash/flash.cu:401-417`)
  tiles rows in 8-row groups and used to stop at 4 tiles = 32 rows, so at m=33 the HC down/up kernels never process row
  32 and its mixer input is stale prefill data; its argmax is emitted as the step's bonus token. That is case **(v)**
  with a very specific look: the 33-row step *accepts fully* (the accept scan never compares row 32's own output), the
  text is wrong anyway, and rows 0..31 are identical to arm A. Note the worktree carries that fix as an uncommitted
  hunk (`git diff src/flash/flash.cu`), so **the bug only reproduces on a build without it** (section 5).
* **`docs/ROW32-DRAFT.md`: the plan is latched ahead of the drafts.** `BgReq.rows` serves `ahead` steps while the drafts
  are rewritten every step; a 33-row plan over a step that wrote only 31 drafts leaves `svt_` slots `32..` stale (no
  writer ever clears them), so the last row verifies a dead word. That is a **dead suffix** (row (vi) in section 4):
  `first_bad = 31`, `draft_ok = 0`, accept collapses, but the *text* stays correct - it explains the 0.466 without
  explaining the wrong text, which is why the two are distinguishable.

---

## 2. Design rules the probes obey

1. **Host-side only.** Every probe is a `cudaMemcpyAsync` on the worker's own stream `st_` plus a host `fprintf`.
   Nothing is added to a kernel, a launch, or a graph node, so an arm's behaviour is bit-identical with and without
   the probe (the script checks this with a `FLASH_ROW32=0` arm when the probed arms agree).
2. **Outside the CUDA graph.** `batch_launch` and `batch_finish` run on the host every step even when the body is a
   replayed graph, so the probes fire per step with the default `FLASH_GRAPH=1` - no need to turn graphs off.
3. **Read what the kernel read.** `svt_` is sampled in `batch_launch` *after* `sv_stash()` and before the launch;
   `rpos_/rbase_/rslot_/bvt_/otok_` are sampled in `batch_finish` after its `cudaStreamSynchronize` and before any
   next launch. The accept predicate is then recomputed on the host from the same words `k_accept_b` compared
   (`src/flash/flash_batch.cuh:331`), so an (iv) verdict is a contradiction between two readings of one array.
4. **Bounded output.** 16 verbose steps (a long step is followed at once by the first m=33 one, so both fit) plus
   40 compact `stop` lines.

---

## 3. The probe set

All five are one env var: `FLASH_ROW32=1`. Everything below lives in the 5 hunks of section 7.

### P0 (a) the plan: rows / lim / blk per step

**Where:** `row32_pre`, called from `Worker::batch_launch` at `src/flash/flash_batch.cuh:889` (after `bseg_h_` is
filled, before the launch). `blk` is not known there - it arrives as the step's own result, so it is printed on the
`stop` line as `blk_next` (the match the step found for its next plan); step N's `blk_next` is step N+1's `blk`.

**Format** (one `plan` + one `seg` per segment, per step):

```
[row32] plan rank=1 step=7 nseg=1 k=2 m=33 rows=33 lims=32
[row32] seg rank=1 step=7 seg=0 slot=0 svp=812 svpos=812 base=512 rows=33 lim=32
```

* `rows`/`lims` are the caller's plan (what `brows()`/`lkb::seg_rows` produced, `src/flash/flash_capi.cpp:8282`,
  `src/lk_budget.h:237`); `m` is their sum and the launch geometry.
* `svp` is the **device** position word `svp_[2*slot]`; `svpos` is the **host** counter of the next verify row
  (`svpos_`). They must be equal before the step; if they are not, the position bookkeeping - not the row metadata -
  is the fault.
* `base` is `bases[slot] * p_.own`, i.e. exactly what `kvrb_h_` gets at `src/flash/flash_batch.cuh:888`.

**Arm A:** `m=32 lims=31`, `k=2`, the same `blk_next` as arm B up to the first divergence.
**Arm B:** `m=33 lims=32` on the first long step, then `blk_next` and `rows` collapse (the 11.38 rows/step of section 9).

### P1 (b) the drafts the device will verify: indices 28..40 of `vtok_`/`svt_`

**Where:** same `row32_pre`; reads `svt_ + slot*(MAXM+1)` (41 ints: row 0 is the pending token, rows 1.. are the
drafts `k_bmeta` will copy into `bvt`) and prints them.

```
[row32] draft rank=1 step=7 seg=0 tok0=4711 d1=812 d2=813 v28..40="813 814 815 816 817 818 819 820 821 822 823 824 825"
```

`v28..40` position 0 is index 28, position 4 is index 32 - the token arm B verifies as its last row.

**Arm A:** 13 numbers, of which only indices 28..31 are drafts (index 32+ is a stale word from an older step that
arm A did not write and does not verify).
**Arm B:** indices 28..32 are all real drafts; index 32 is the new one - and it must equal arm A's `argmax` at t=31
(see P4). That equality is the whole (i) test.

### P2 (d) row 32's position / KV base / slot as `k_bmeta` wrote them vs expected

**Where:** `row32_post`, called at the end of `Worker::batch_finish` (insert immediately before `lpb_last_ = false;`,
`src/flash/flash_batch.cuh:1198`). Expected values come from P0's snapshot. `k_bmeta` writes them at
`src/flash/flash_batch.cuh:27-30`.

```
[row32] meta rank=1 step=7 t=32 rpos=844 rbase=512 rslot=0 bvt=817 exp_rpos=844 exp_rbase=512 exp_slot=0 exp_bvt=817 ok=1
```

Printed for t in [28, min(40, m-1)] per segment. `ok=0` names the field by elimination: `rpos` differs -> ii,
`rbase`/`rslot` differ -> iii, `bvt` differs -> i (the token got lost between the stash row and the row table).

**Arm A:** t=28..31 exist and are `ok=1`; there is no t=32 line (the row does not exist).
**Arm B:** t=28..31 identical, plus t=32. If all of them are `ok=1`, the metadata is *not* the fault - and the
hypothesis space shrinks to i (via P1/P4), iv (via P3) or v.

### P3 (c) the accept scan: the compared pair per row, up to the first mismatch

**Where:** same `row32_post`. Recomputes `k_accept_b`'s loop verbatim on the host:

```
    const int kl = std::min(r1 - r0 - 1, q.lim[i]);            // k_accept_b: min(srow[s+1]-r0-1, lim[s])
    const bool mt = (bvt[r0+t+1] == otok[r0+t]) && otok[r0+t] != EOS && otok[r0+t] != EOS + 2;
    if (mt) host_a = t + 1; else { first_bad = t; break; }
```

and prints one line per compared row up to and including the first mismatch, then the summary (which also carries
`blk_next` = the `blk` of the next plan):

```
[row32] acc rank=1 step=7 seg=0 t=30 draft=815 argmax=815 match=1
[row32] acc rank=1 step=7 seg=0 t=31 draft=816 argmax=816 match=1
[row32] stop rank=1 step=7 seg=0 rows=33 lim=32 dev_a=32 dev_cnt=33 host_a=32 first_bad=-1 bacc=32 blk_next=33
```

`dev_a`/`dev_cnt` come from the device's own bookkeeping (`bem_h_[i][0]`, the `a+1` `k_accept_b` wrote); `host_a` is
the recomputation. **They must agree.**

**Arm A:** `dev_a=host_a=31`, `first_bad=-1`, `lim=31`.
**Arm B (healthy 33-row step):** `dev_a=host_a=32`, `first_bad=-1`.
**Arm B (the bug):** the position of the first mismatch is the single most informative number in the run:
`first_bad=31` -> only the last comparison is wrong (i/iv), `first_bad<=0..30` -> rows that exist in both arms
already differ at m=33 (v), `dev_a != host_a` -> iv.

### P4 (e) the logits of row 32: its argmax token

**Where:** same `row32_post`, reads `otok_` (the head's per-row output; temperature 0 in the arm, so it is the
greedy argmax).

```
[row32] pick rank=1 step=7 t=31 in=816 argmax=817 next=817 fresh=1
[row32] pick rank=1 step=7 t=32 in=817 argmax=818 next=0 fresh=0
```

`in` is the row's input token, `argmax` its head output, `next` the stash word at index+1, `fresh` = 1 when that
word was written by this step (t+1 <= last draft). **A `fresh=0` line's `next` is a stale word and must not be read
as ground truth** - the last row's continuation is never in `svt_`; that is exactly why P1's cross-arm comparison
exists.

**Arm A:** t=28..31, `argmax(t=31)` = the step's last emitted token = the model's answer for 'what follows 816'.
**Arm B:** t=28..31 must repeat arm A's `argmax` value for value (`same_rows`); t=32 gives the 33rd row's argmax.

---

## 4. Decision table

Read the **first 33-row step of arm B** (call it S). A = LMAX=31 (32 rows), B = LMAX=32 (33 rows).
`same_rows` = P4 argmax equal for t=28..31 in both arms; `draft_ok` = `B.v[32] == A.argmax(t=31)`.

| verdict | P0/P1 (drafts) | P2 (meta t=32) | P3 (accept) | P4 (pick) | what it means |
|---|---|---|---|---|---|
| **(i) wrong token** | `prefix_ok` (v28..31 equal) but `v[32] != A.argmax(t=31)`; no shift | `ok=1`, `bvt[32]==v32` | `first_bad=31`, `dev_a=host_a=31` | t=28..31 `same_rows=1` | the verify is right, the **draft supply** wrote a wrong 32nd token: `k_lk_pick_b` (`flash_batch.cuh:825`), the corpus pick / its `len`, or the history the pick read |
| **(i') draft shift** | `B.v[28..31] != A.v[28..31]` (typically off by one) | `ok=1` | first mismatch at the shift | `same_rows=1` | the pick's index arithmetic at `L == lmax == 32` (off-by-one between the match start and `v[1+i]`) |
| **(ii) wrong position** | prefix ok | `ok=0` on **rpos only** (`rpos != svp + j`) | first step may accept fully; **later** `stop` lines show `first_bad` small | t=32 argmax plausible but wrong | `k_bmeta`'s `rpos` (`:27`) or the `svp` it read; the KV row is filed/attended at the wrong key |
| **(ii') position counter drift** | prefix ok | `ok=0` on rpos for **all** j, same delta | `host_a == dev_a` still | - | not row metadata: `svp != svpos` on the `plan` line - the accept/commit bookkeeping (`k_accept_b`'s `svp[2*slot] += a+1`) is ahead/behind |
| **(iii) wrong KV slot/base** | prefix ok | `ok=0` on **rbase** and/or **rslot** (rpos ok) | first step may accept fully, text goes wrong **later** (a foreign region was written) | - | `k_bmeta`'s `rbase/rslot` (`:28-29`), or the caller's `bases[]` (`flash_pp.cpp:1204`, `bbases_`): compare `base` on the `seg` lines across arms - a base that moved only in arm B is this case |
| **(iv) wrong accept comparison** | prefix ok, `draft_ok=1` | `ok=1` for t=28..32 | **`dev_a != host_a`**: the printed `match=1` lines say row 31 matched, the device's count says it did not | `same_rows=1` | `k_accept_b` itself (`:331`): the `lim`/`srow` it used, `e[0]`, the `kMaxStepOut` clamp, or the EOS guard stopping the scan |
| **(v) compute** | prefix ok, `draft_ok=1` | `ok=1` for t=28..32 | S accepts **fully** (`first_bad=-1`, `dev_a=32`): the scan never compares row 32's own output, so the wrong token is emitted as the bonus token - or, if `same_rows=0`, the rows below already differ | `same_rows=1` for t=28..31; **t=32's argmax is not the continuation** (a stale-epoch token, not a near-tie) | nothing in the metadata: the m=33 row set is computed differently. The HC ladder of `docs/ROW32-BUG.md` is exactly this shape. Go to section 6 |
| **(vi) dead suffix** | `prefix_ok=0` in the tail: `v[32]` (and above) is not a fresh draft - it repeats a word an earlier step left there, and the previous `stop` line's `blk_next` is smaller than this step's `rows - 1` | `ok=1` (`bvt` copies the stale word faithfully) | `first_bad=31`, `dev_a=host_a=31`, `lim=32` | `same_rows=1`, t=32 emitted but never compared | the plan outran the drafts (latched `BgReq.rows` vs a fresh pick): an **accept-only** defect - it halves `accept_rate` and `rows/step` but cannot wrong the text, because rows 0..31 stay right |
| **(0) not reproduced** | `B.m <= 32`, or `A.m != 32`, or reply text identical | - | - | - | the arm never reached 33 rows, or the probe hides the bug: read `planB` and run with `VERIFY_BUG=1` (the script does it) |

Two invariants that make the table safe to read:

* `dev_a == host_a` on the first 33-row step rules out (iv) by construction.
* `ok=1` for every field at t=32 rules out (i) at the token-table level, (ii) and (iii); what remains is the draft
  *value* (P1 cross-arm), the accept count (P3), or the compute (v).

---

## 5. The run

One run, one command, ~10-15 min wall, nothing written inside the repo:

```
IMG=qengine:row32 bash /data/qe-wt/mig230/bench/w64/row32.sh
```

`IMG` must be a build of this tree with the section-7 patch applied (`docker build -f Dockerfile -t qengine:row32 .`);
`src/` is read-only for the probe author, so building it is the operator's step. Two builds matter:

* **the bug build** - the tree with the uncommitted `NT_LAUNCH` hunk absent (`git diff src/flash/flash.cu` shows it:
  the ladder stops at `KERNEL<4>`). At HEAD that line is the 4-tile ladder, so a copy of the tree with
  `src/flash/flash.cu` at HEAD plus the probe patch is the reproducing build;
* **the fixed build** - the current worktree. Run it through the same two arms: arm B must become identical to arm A
  (and `pick t=32` consistent). That is the post-fix regression check of the same probe, and it costs one script run.

The script runs arm A (`FLASH_BLK_LMAX=31`) and arm B (`=32`), both with `FLASH_ROW32=1`, on the warm fixture
(`--warm 1 --conc 1 --reqs 2 --scenarios repeat,edit --max-tokens 400`), its own port 18103, its own corpus dir per
arm, and removes its containers first and on exit. Then it prints:

1. `[row32] lines:` per arm and the `[lkstats]` line (`accept_rate`, `rows/step`);
2. a `diff -y` of the two `[row32]` streams (only differing lines);
3. the S step side by side: drafts, `same_rows`, `draft_ok`, `meta t=32`, the `acc`/`stop` numbers, `pick t=32`;
4. the text parity of every request of the two arms, and
5. **`VERDICT:`** - the decision-table row above, computed, not eyeballed.

What a healthy arm A step looks like (shape, not data):

```
[row32] plan rank=1 step=7 nseg=1 k=2 m=32 rows=32 lims=31
[row32] seg rank=1 step=7 seg=0 slot=0 svp=812 svpos=812 base=512 rows=32 lim=31
[row32] draft rank=1 step=7 seg=0 tok0=4711 d1=812 d2=813 v28..40="813 814 815 816 817 ..."
[row32] acc rank=1 step=7 seg=0 t=30 draft=815 argmax=815 match=1
[row32] acc rank=1 step=7 seg=0 t=31 draft=816 argmax=816 match=1
[row32] stop rank=1 step=7 seg=0 rows=32 lim=31 dev_a=31 dev_cnt=32 host_a=31 first_bad=-1 bacc=31 blk_next=32
[row32] meta rank=1 step=7 t=28 rpos=840 rbase=512 rslot=0 bvt=813 exp_rpos=840 exp_rbase=512 exp_slot=0 exp_bvt=813 ok=1
[row32] pick rank=1 step=7 t=31 in=816 argmax=816 next=817 fresh=0
```

Note `fresh=0` on t=31 here: that `next` is the stale word, and it is *not* what the comparison used - the
`acc` line is (it compared `bvt[32]`, which arm A does not have, so its scan simply stops at `lim=31`).

---

## 6. Tier 2, only if the verdict is (v) compute

Order of cost:

**2a.0 No new code: the `NT_LAUNCH` build.** Build the worktree as it stands (the 8-tile ladder) and run `row32.sh`
against it. If arm B comes out identical to arm A, the HC-ladder finding is confirmed as *the* cause of the text, and
what is left of the 0.466 is the latched-rows (vi) defect. If arm B is still wrong, the ladder is not the whole story -
continue with 2a/2b.

**2a. Env A/Bs on the already-present row-shape switches** (no new code, 4 extra arms on the same fixture; an arm
whose text becomes identical to arm A at LMAX=32 names the branch):

| env | what it disables | why it is on the list |
|---|---|---|
| `FLASH_HEAD4R=0` | the INT4 screen + exact top-R head (`Worker::head`, the `if (!draft && h4r_ > 0 && m <= kH4MaxRows ...)` branch; `kH4MaxRows = 64` in `src/kernels/head4r.cuh:9`) | the head decides the emitted token: without the screen it is a plain `gemv_w8` + top-k |
| `FLASH_DN_QK=0` | the DeltaNet q/k precompute and its `k_dn_qk`/`k_dn_rec_bq` pair (`flash_batch.cuh:546-553`; on for `m >= qkp = 9`) | swaps a whole row-loop pair for the older `k_dn_rec_b` |
| `FLASH_MOE_DN_1W=1` | the MoE down one-warp path (`Worker::moe_dn_1w`, `flash_batch.cuh:662`) | a different row loop over the same rows |
| `FLASH_GRAPH=0` | the captured batch graph (sanity: must change nothing) | if the text changes here, the fault is in what the graph froze, not in a kernel |
| *no-ops at 33 rows* | `FLASH_KS_MIN_ROWS`/`FLASH_DNAB_KS` need `bnseg_ >= 2`; `FLASH_IDX_LT` needs `rows > MAXM`; `FLASH_QD_KV1_DEC` keys on `m > 16` | all three already sit on the same side of their comparison at 32 and 33 rows |

**2b. Layer bisect with the existing residual dump.** `FLASH_GRAPH=0`, arm A with `FLASH_BDUMP=/tmp/row32/bd/a` and
arm B with `FLASH_BDUMP=/tmp/row32/bd/b` (make the directory first) writes, per step, `<prefix>.r<rank>.s<step>` =
`[48][2][rows][10240]` floats (after every mixer and every MoE, segment
0's rows - row 32 included). Align the two arms by content, not by file name (the counter is the dump's own), and
take the max |difference| of rows 0..31 per layer:

```
python3 - <<'PY'
import glob, os, numpy as np
L, PARTS, W = 48, 2, 10240
def load(p):
    rows = os.path.getsize(p) // (L * PARTS * W * 4)
    return np.fromfile(p, dtype=np.float32).reshape(L, PARTS, rows, W), rows
def first_with(d, rows):           # the dump's own step counter is not comparable across arms: go by the shape
    for p in sorted(glob.glob(d + '.r*.s*'), key=os.path.getmtime):
        a, n = load(p)
        if n == rows:
            return a
    raise SystemExit('no %d-row dump under %s' % (rows, d))
A = first_with('/tmp/row32/bd/a', 32)   # arm A, first 32-row step
B = first_with('/tmp/row32/bd/b', 33)   # arm B, first 33-row step
for li in range(L):
    for p in range(PARTS):
        d = np.abs(A[li, p, :32] - B[li, p, :32]).max()
        if d > 0: print('first divergence: layer %d part %d max|d| %.3g' % (li, p, d)); raise SystemExit
print('rows 0..31 identical through every layer: the damage is in row 32 itself (KV write / last row)')
PY
```

`row 32`'s own write is the second thing to look at there: rows 0..31 identical + row 31's argmax still wrong means
the last row's KV write moved under the *previous* rows (the region is `cap * period` long and `fits_now` is the
only guard, `flash_capi.cpp:8585`).

---

## 7. The patch

Five hunks, two files, ~95 added lines, no kernel touched. `+` lines are new; the anchors are the current lines.

### H1 `src/flash/flash.h:1253` - declarations (after `void batch_finish(int* out, int* cnt);`)

```
    // [row32] FLASH_ROW32=1 (docs/ROW32-PROBE.md): host-side row-32 probe, no kernel change. row32_pre in
    // batch_launch (the plan and the drafts the step will verify), row32_post in batch_finish (the row metadata
    // k_bmeta wrote, the accept scan recomputed from the arrays k_accept_b read, the head's per-row outputs).
    void row32_pre(int nseg, int k, int m, const int* slots, const int* bases, const int* lims, const int* rows);
    void row32_post(int* out, int* cnt);
```

### H2 `src/flash/flash.h:1523` - state (after `std::vector<int> bslots_;`)

```
    // [row32] what batch_launch saw, so batch_finish can print the expected values next to what k_bmeta wrote
    struct Row32 {
        int on = 0, step = 0, printed = 0, tail = 0, verbose = 0, nseg = 0, k = 0, m = 0;
        int srow[MAXM + 1] = {}, slot[MAXM] = {}, lim[MAXM] = {}, rows[MAXM] = {}, svp[MAXM] = {}, svpos[MAXM] = {};
        int base[MAXM] = {}, svt[MAXM][41] = {};
    } r32_;
```

### H3 `src/flash/flash_batch.cuh:889` - the call (after the `bseg_h_` fill loop, before the `bcon_` block)

```
    row32_pre(nseg, k, m, slots, bases, lims, rows);  // [row32] FLASH_ROW32=1
```

### H4 `src/flash/flash_batch.cuh:1145` - the two bodies (insert before `void Worker::batch_finish(...)`, now at `:1145`)

```
// [row32] FLASH_ROW32=1: the plan and the drafts the step is about to verify (docs/ROW32-PROBE.md). Host-side only;
// every read is on st_ and synchronised - this is a correctness run, not a measurement.
void Worker::row32_pre(int nseg, int k, int m, const int* slots, const int* bases, const int* lims, const int* rows) {
    static const bool on = env_int("FLASH_ROW32", 0) != 0;
    if (!on || !p_.last()) return;
    Row32& q = r32_;
    q.on = 1;
    q.step += 1;
    q.nseg = std::min(std::max(nseg, 1), MAXM);
    q.k = k;
    q.m = m;
    q.srow[q.nseg] = m;
    q.verbose = (q.printed < 16 && (m >= 32 || q.step == 1)) ? 1 : 0;
    for (int i = 0; i < q.nseg; i++) {
        const int s = slots[i];
        q.slot[i] = s;
        q.srow[i] = bsrow_h_[i];
        q.rows[i] = rows ? rows[i] : k + 1;
        q.lim[i] = lims ? lims[i] : k;
        q.base[i] = bases ? bases[s] * p_.own : kvrb_h_[s];
        q.svpos[i] = (s >= 0 && s < (int)svpos_.size()) ? svpos_[s] : -1;
        int v[41] = {}, c[2] = {0, 0};
        CUDA_CHECK(cudaMemcpyAsync(v, svt_ + (size_t)s * (MAXM + 1), sizeof v, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(c, svp_ + (size_t)2 * s, sizeof c, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        for (int j = 0; j < 41; j++) q.svt[i][j] = v[j];
        q.svp[i] = c[0];
    }
    if (!q.verbose) return;
    q.printed += 1;
    std::string rs, ls;
    for (int i = 0; i < q.nseg; i++) {
        rs += (i ? "," : "") + std::to_string(q.rows[i]);
        ls += (i ? "," : "") + std::to_string(q.lim[i]);
    }
    fprintf(stderr, "[row32] plan rank=%d step=%d nseg=%d k=%d m=%d rows=%s lims=%s\n", p_.rank, q.step, q.nseg, k, m,
            rs.c_str(), ls.c_str());
    for (int i = 0; i < q.nseg; i++) {
        fprintf(stderr, "[row32] seg rank=%d step=%d seg=%d slot=%d svp=%d svpos=%d base=%d rows=%d lim=%d\n", p_.rank,
                q.step, i, q.slot[i], q.svp[i], q.svpos[i], q.base[i], q.rows[i], q.lim[i]);
        fprintf(stderr, "[row32] draft rank=%d step=%d seg=%d tok0=%d d1=%d d2=%d v28..40=\"", p_.rank, q.step, i,
                q.svt[i][0], q.svt[i][1], q.svt[i][2]);
        for (int j = 28; j <= 40; j++) fprintf(stderr, "%s%d", j == 28 ? "" : " ", q.svt[i][j]);
        fprintf(stderr, "\"\n");
    }
}

// [row32] FLASH_ROW32=1: the per-row metadata, the accept scan recomputed on the host, the head's outputs.
void Worker::row32_post(int* out, int* cnt) {
    (void)out;
    Row32& q = r32_;
    if (!q.on) return;
    const int m = std::min(q.m, MAXM);
    if (m <= 0) return;
    int rpos[MAXM] = {}, rbase[MAXM] = {}, rslot[MAXM] = {}, bvt[MAXM] = {}, otok[MAXM] = {}, baccv[MAXM] = {};
    CUDA_CHECK(cudaMemcpyAsync(rpos, rpos_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(rbase, rbase_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(rslot, rslot_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(bvt, bvt_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(otok, otok_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(baccv, bacc_, (size_t)q.nseg * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (int i = 0; i < q.nseg; i++) {
        const int r0 = q.srow[i], r1 = q.srow[i + 1], slot = q.slot[i];
        const int kl = std::min(r1 - r0 - 1, q.lim[i]);
        int host_a = 0, first_bad = -1;
        for (int t = 0; t < kl; t++) {
            const int d = (r0 + t + 1 < m) ? bvt[r0 + t + 1] : -1;
            const bool mt = d == otok[r0 + t] && otok[r0 + t] != EOS && otok[r0 + t] != EOS + 2;
            if (q.verbose && t <= 39)
                fprintf(stderr, "[row32] acc rank=%d step=%d seg=%d t=%d draft=%d argmax=%d match=%d\n", p_.rank, q.step, i,
                        t, d, otok[r0 + t], (int)mt);
            if (mt) host_a = t + 1;
            else { first_bad = t; break; }
        }
        const int dev_a = std::max(0, cnt[i] - 1);
        if (!q.verbose && first_bad < 0 && dev_a == host_a) continue;
        if (!q.verbose && q.tail >= 40) continue;
        if (!q.verbose) q.tail += 1;
        fprintf(stderr, "[row32] stop rank=%d step=%d seg=%d rows=%d lim=%d dev_a=%d dev_cnt=%d host_a=%d first_bad=%d bacc=%d "
                        "blk_next=%d\n", p_.rank, q.step, i, q.rows[i], q.lim[i], dev_a, cnt[i], host_a, first_bad, baccv[i],
                batch_lk(i));
        if (!q.verbose) continue;
        for (int t = 28; t < std::min(m, 41); t++) {
            if (t < r0 || t >= r1) continue;
            const int j = t - r0, erp = q.svp[i] + j, ebv = (j <= 40) ? q.svt[i][j] : -1;
            fprintf(stderr, "[row32] meta rank=%d step=%d t=%d rpos=%d rbase=%d rslot=%d bvt=%d exp_rpos=%d exp_rbase=%d "
                            "exp_slot=%d exp_bvt=%d ok=%d\n", p_.rank, q.step, t, rpos[t], rbase[t], rslot[t], bvt[t], erp,
                    q.base[i], slot, ebv,
                    (int)(rpos[t] == erp && rbase[t] == q.base[i] && rslot[t] == slot && bvt[t] == ebv));
            const int nx = (j + 1 <= 40) ? q.svt[i][j + 1] : -1;
            fprintf(stderr, "[row32] pick rank=%d step=%d t=%d in=%d argmax=%d next=%d fresh=%d\n", p_.rank, q.step, t,
                    bvt[t], otok[t], nx, (int)(j + 1 < r1 - r0));
        }
    }
}
```

### H5 `src/flash/flash_batch.cuh:1198` - the call in `batch_finish` (after the per-segment loop, immediately before `lpb_last_ = false;`)

```
    row32_post(out, cnt);  // [row32] FLASH_ROW32=1
```

| hunk | file:line | what |
|---|---|---|
| H1 | `src/flash/flash.h:1253` | 2 method declarations |
| H2 | `src/flash/flash.h:1523` | `Row32` struct + `r32_` member |
| H3 | `src/flash/flash_batch.cuh:889` | `row32_pre(...)` call |
| H4 | `src/flash/flash_batch.cuh:1145` | the two function bodies |
| H5 | `src/flash/flash_batch.cuh:1198` | `row32_post(out, cnt)` call |

Build cost: H2 touches `flash.h`, so most translation units recompile (plus `flash.cu`, which `#include`s
`flash_batch.cuh` at its end). Nothing else in the tree has to change.

---

## 8. Caveats

* **Timing.** The probes add ~3 host syncs and 6 small D2H copies per step. tok/s from this run is not comparable
  with section 9; read the text, the [row32] lines and `[lkstats] accept_rate`. If the bug disappears with the probe
  on, that is a finding (a race), and `row32.sh` has the `FLASH_ROW32=0` arm (`VERIFY_BUG=1`, default) to prove it.
* **Graphs stay on.** The probes sit in `batch_launch`/`batch_finish`, outside the capture, so `FLASH_GRAPH=1`
  (the arm's default) is fine and the replayed graph is the same one the buggy build replays.
* **Pipeline stages.** Gated on `p_.last()`: with PP only the last stage prints; with TP every rank prints (same
  content, distinguished by `rank=`). Row metadata exists on every stage, but accept/head/argmax only on the last.
* **One slot per launch.** Reproduce at `c=1` (`nrun=1`): with two slots in one launch `lkb::cap` (`lk_budget.h:72`)
  cuts a segment to its fair share and the long rows may never reach 33.
* **Forced segments** (`qe_force`, `bcon_`) upload their drafts at `flash_batch.cuh:899`, i.e. *after* `row32_pre`;
  their `draft` line would be stale. Not part of this arm.
* **`pick ... next` on the last row is stale** (`fresh=0`): the stash row holds no draft past the last verified one.
  The ground truth for the 32nd draft is arm A's `argmax(t=31)`, not `next`.
* **`svp` vs `svpos`** are two counters of the same thing (device word vs host mirror); a mismatch is itself a
  finding and points at the accept/commit bookkeeping rather than the row metadata.
* **TP lookahead.** In the TP batched path `batch_launch` is issued *ahead* of the previous `batch_finish`
  (`batch_launch_ahead`, `flash.h:1268`), so `row32_pre`'s sync would serialize the lookahead. The measured arm is
  the pp-persistent path (`FLASH_PP_LOOKUP=1`, `FLASH_PPB_PERSIST=1`), where every step is finished before the next
  launch - run the probe there, as `row32.sh` does.

---

## 9. Where everything is

| thing | file:line |
|---|---|
| `k_bmeta` (row metadata; `rpos` :27, `rbase/rslot` :28-29, `bvt` :30) | `src/flash/flash_batch.cuh:14-31` |
| `k_bmeta` launch (`<<<1, MAXM>>>`, the audit fix) | `src/flash/flash_batch.cuh:773` |
| `k_accept_b` (the scan the P3 probe mirrors) | `src/flash/flash_batch.cuh:320-346`, comparison at `:331` |
| `k_next_b` (next pending token + MTP drafts) | `src/flash/flash_batch.cuh:800` |
| `k_lk_pick_b` (long lookup drafts, `lmax`) | `src/flash/flash_batch.cuh:825`, body `:439-474` |
| `batch_launch` / `batch_finish` | `src/flash/flash_batch.cuh:849` / `:1145` |
| plan: `brows` (pp-persist + TP), `lkb::fit` | `src/flash/flash_capi.cpp:8282`, `:8392` |
| plan: pp-persist group rows (`seg_rows`, `bg_after_step`, `blks`) | `src/flash/flash_pp.cpp:1158`, `:1254`, `:1206` |
| `[lkstats]` / `[lkdrop]` | `src/flash/flash_capi.cpp:7934` / `:7935` |
| the arm scripts this one follows | `bench/w64/ladder31.sh`, `bench/w64/iso.sh` |

Run: `IMG=qengine:row32 bash bench/w64/row32.sh`; evidence under `/tmp/row32-probe/run-<stamp>/`.
