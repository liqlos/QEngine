# DFlash2 C=1 (`FLASH_DFLASH_PP=2`) regression — history bisect and the confirming experiment

Read-only analysis of `/home/aleksei/Projects/homelab/ai/qengine` at HEAD `509d369` (2026-12-14). No `src/` edits, no builds, no GPU jobs,
no git writes. Every claim below is either a line of code at HEAD or a raw arm JSON already in `bench/w64/results/`.

**Verdict (short).** The C=1 arm did not regress architecturally — it lost its *draft input*. It still runs the
non-batched drafter body (`dfl_batch(nseg==1)`, `flash_dfl.cuh:1574-1586`), still on the single ring `dfl_->ringd`;
the per-slot `DflSlot` rings are not even allocated unless `FLASH_DFLASH_BATCH != 0` (`flash_dfl.cuh:1068-1082`).
What changed is one line: commit **`d3d280e`** (04:11) gated the trunk tap hook on `dfl_->bn_step`
(`flash_batch.cuh:700`), and `bn_step` is **false** in exactly this path (`FLASH_DFLASH_BATCH=0`). The tap ring
`Dfl::tring` has exactly one producer (`flash_dfl.cuh:1191`, inside `dfl_tap`) and the C=1 step is its only PP
consumer (`flash_dfl.cuh:1582`), so the block now drafts from rows nobody wrote this step: mean acceptance length
**1.04**, 11 accepted of 573 drafted, and the arm emits its anchor token per step — 96.1 per-stream against 321.9
the same arm measured three hours earlier (3.35x). The warm-up guard, keyed by drafter since `180f71c`, turns that
same zero-acceptance window into the 0-token arm.

---

## 1. The two ends of the bisect

| end | image | commit | when | C=1 edit, mtp-k | agg | per-stream | acceptance |
|---|---|---|---|---|---|---|---|
| **good** | `qengine:w64-aimd4` | `5efbbc0` | 2026-12-13 23:51 (`a_out` stamp) | 6 | 248.2 | **321.9** | 94.4 % |
| **good** | `qengine:w64-aimd4` | `5efbbc0` | fresh, k=6 | 6 | 280.0 | 294.9 | 77.3 % |
| **bad** (guard off) | `qengine:w64-r12` | `9490058` | 2026-12-14 07:18 (`g_dfl_nowarm`) | 2 | 88.7 | **96.1** | 1.9 %, AL 1.04 |
| **bad** (guard on) | `qengine:w64-r12` | `9490058` | 07:15 (`dflb_c1`) | 6 | 0.0 | — | arm dies |

Provenance of the two ends, checked:

* `a_out.json` carries `"image": "qengine:w64-aimd4"`, `FLASH_DFLASH_PP=2`, `--mtp-k 6`, stamp `23:51:56`. The tree
  commit in force at 23:51 is `5efbbc0` (`fix(w64): … dflash2 in pp works`, 23:05; the next commit is `faeb67e`,
  23:56). The image is gone from the box, but the JSON is in git (`faeb67e`).
* `qengine:w64-r12` was created 06:48 and `docs/REPORT-FINAL-v4.md:210` records it as a clean build of HEAD `9490058`
  (06:25). `git diff --stat 9490058..509d369 -- src/ server/` is **empty**, so r12 is code-identical to HEAD. The
  failing numbers above are therefore HEAD numbers.
* The working build and HEAD are separated by **65 commits**, of which **19 touch code** (see §2).

Note on the numbers quoted in the brief: `364.0 agg / 476.5 per-stream` is MTP at **mtp-k 6** (`dflb_mtp`), not at
mtp-k 2. At mtp-k 2 the MTP reference on the same image is **250.1 / 317.4** (`g_int6`, INT6 checkpoint, AL 2.99)
or 269.0 / 344.6 with KF4 (`g_kf4`). Both ratios are real and both are in the docs: 317.4/96.1 = **3.30x** (the
"3.3x slower than MTP" claim at equal k), and 476.5/96.1 = **4.96x** (the `W64.md` §17.1 sentence). The fix
threshold below is pre-registered against the k of the arm actually run.

---

## 2. Every commit in `5efbbc0..HEAD` that touches the C=1 path

`git log --first-parent 5efbbc0..HEAD -- src/flash/{flash_dfl.cuh,flash_batch.cuh,flash_capi.cpp,flash_pp.cpp,
flash_guards.h,flash.cu,flash.h}` — 19 commits, chronological. "C=1?" is the question *can this touch the
`FLASH_DFLASH_PP=2`, one-conversation, drafter-loaded step* (not the batched one).

| # | commit | time | files | what it changed | C=1? | 3x? | zero? |
|---|---|---|---|---|---|---|---|
| 1 | `faeb67e` | 23:56 | capi | `FLASH_LK_AIMD` width policy (**off**), `blk_last/blk_full` publish | lookup rows only, aimd off | no | no |
| 2 | `736d325` | 00:29 | capi | `[lkdrop]` counters, cost policy (**off**), row budget for C>1 | counters + C>1 planner | no | no |
| 3 | `1f85398` | 00:59 | cu | 8-row tile ladder stopped at 32 rows — every row above never computed | kernels, m≥33 only | no (m=k+1≤8) | no |
| 4 | `b550db4` | 01:14 | cu | two more 32-row ceilings (FX MoE, conf head) | same | no | no |
| 5 | `329010e` | 01:44 | cu | `FLASH_HC_DEC_MAX`, decode HC path above 40 rows | same | no | no |
| 6 | `6b4c232` | 02:15 | cu, pp | router split-K gemv aborted any batch > 32 rows | crash fix | no | no |
| 7 | `8a11c5b` | 02:39 | capi | clamp the pipeline take to the caller stride (64 ints/slot) | take/accept accounting | no | no (C=1 takes ≤ k+1) |
| 8 | `27c3cdc` | 02:52 | cu | batch-invariant switch, value-proportional rows (C>1) | flag, off | no | no |
| 9 | `4c4a983` | 03:03 | capi, pp | `FLASH_PF_ROUND` prefill pass granularity (**off**), `FLASH_PPB_MB_*` | prefill only | no | no |
| 10 | **`b39ac33`** | 03:10 | dfl, batch | **per-slot ring architecture lands** (`DflSlot`, `Dfl::sl/rings`, `bn_step`, `dfl_->crp`, `k_kv_ctx(Ring*)`, slot invalidation) | C=1 keeps `ringd`; adds `!bn_step` guards only | no | no |
| 11 | **`5f513cf`** | 03:26 | batch, dfl, guards, pp, cu | guards wired: `fg_warm_note`/`fg_width_check`, prefill per-slot ring, `fg_warm_reset` | **yes** — guard notes every DFlash2 step | via guard only | only through the guard |
| 12 | **`48cbd44`** | 03:33 | batch, dfl, capi, cu | guard sampling in `batch_finish`; `fg_width_check` in `dfl_batch`; `hc_read` flush fix | **yes** — `fg_warm_note` for `fg_pp && bnseg_==1` | no | only through the guard |
| 13 | `3f8d124` | 04:07 | capi, pp | row clamp to the 64-int budget (R rounds × rows), C>1 | C>1 rows | no | no |
| 14 | **`180f71c`** | 04:10 | dfl, guards | width check `min(kv, BLK-1)`; **warm window keyed by drafter** | **yes** — makes the guard see DFlash2 alone | no | **turns silent 96 tok/s into 0** |
| 15 | **`d3d280e`** | 04:11 | batch, pp | **`if (dfl_ && dfl_->bn_step) dfl_tap(...)`**; static env read; EVROWS skip without lookup | **yes** — removes the C=1 tap producer | **yes** (1/AL) | **yes** (feeds the guard) |
| 16 | `320fae0` | 04:22 | dfl | `min(kv, BLK-1)` → `min(kv, 7)` in the width check | identical for kv ≤ 7 | no | no |
| 17 | `ecfd524` | 04:35 | capi, pp | `FLASH_PF_TIMER` decode rounds (**off**) | prefill only | no | no |
| 18 | `46b9047` | 05:37 | capi | scheduler park/EDF flags (**off**) | admission only | no | no |
| 19 | `f9b65c6` | 04:14 | h, tests | six CPU-only gate tests | tests | no | no |

Everything else in the window (46 commits) is `docs/`, `bench/`, `server/app.py` or tests.

---

## 3. The C=1 step, traced line by line

`FLASH_DFLASH_PP=2`, one conversation, drafter loaded, `FLASH_DFLASH_BATCH` unset. The PP group step goes
`flash_pp.cpp:1293 → batch_launch` (`flash_batch.cuh:857`).

1. `batch_launch` decides the drafter mode: `bd` is only true with `FLASH_DFLASH_BATCH != 0`, so `dfl_->bn_step =
   false` (`flash_batch.cuh:936-975`, `dfl_->bn_step = bd` at `:970`).
2. The graph / `batch_body` runs the trunk; `trunk_b` sets `curpos_ = rpos_` (`:688`) — the tap ring is indexed by
   the rows' real positions — and then, **at `:700`, writes the taps only if `dfl_->bn_step`**:
   ```c
   // [w64] the taps are only read when the batched drafter is the one drafting this step …
   if (dfl_ && dfl_->bn_step) dfl_tap(li, m, 0, m);
   ```
   With `bn_step == 0` the C=1 step now writes **no** tap rows.
3. After the graph, the C=1 host protocol runs outside the capture (`flash_batch.cuh:1035-1053`): `dfl_tr_step`,
   `dfl_bind(cur_slot_, spos_)`, `dfl_catchup()`, then `dfl_batch(m-1, min(m-1,7), nseg=1, bseg_d_, slots[0])`;
   `ctx_pos` advances at `:1054`.
4. `dfl_batch` takes the **non-batched** branch (`flash_dfl.cuh:1574`, `if (dfl_->bn_step) { … return; }` first,
   then `if (nseg != 1) return;`), i.e. `fg_width_check` → `crp = ringd` →
   **`k_tap_gather(tring, rpos_, tap)` at `:1582`** → `dfl_ctx` → `dfl_block` → `k_dfl_next_b`.
5. `k_tap_gather` (`flash_dfl.cuh:85`) copies `tring[(pos+r) % TR]` verbatim into contiguous tap rows. It does not
   check a tag: if the row was never written, the block reads whatever the ring held 512 positions ago, or at t=0
   uninitialised device memory. The drafts are then structurally wrong and every one is rejected — exactly the
   measured `Mean acceptance length: 1.04, Accepted: 11 tokens, Drafted: 573`.

The only writer of `tring` in the whole engine is `flash_dfl.cuh:1191` (`k_tap_pos`) inside `dfl_tap`; the other two
gathers (`:1606` single-sequence path, `:1857` catch-up) are fed by the same hook. `flash.cu:8681`, `10208`, `10664`,
`10775`, `10928` still call `dfl_tap` unconditionally — but those are the **non-batched trunk**, which PP never runs.
So `d3d280e` is sound for `FLASH_DFLASH_BATCH=1` and for MTP-only arms, and it silently starves `FLASH_DFLASH_PP=2`.

### Why this is a bug and not the new architecture

* The C=1 path does **not** use the per-slot rings: `dfl_->crp = dfl_->ringd` (`flash_dfl.cuh:1578`), `dfl_ctx`
  writes `d.ringd` (`:1221`), and `DflSlot`/`Dfl::sl`/`Dfl::rings` exist only when `FLASH_DFLASH_BATCH != 0`
  (`flash_dfl.cuh:1068-1082`); with the C=1 arm `nslots == 0`, so the rings are not even allocated.
* On the **same image** the batched drafter — which *does* write taps, into `Dfl::tap` by row (`flash_dfl.cuh:1183`)
  — accepts normally: `dflb_batch` edit c=1 **325.9 agg / 420.6 per-stream, AL 4.24, 54.3 % accept**. The block, the
  weights, the ring, the accept path and the chain hand-off are all healthy at HEAD.
* The 3.3x is entirely token yield, not step cost: 420.6 × (1.04/4.24) = 103 tok/s ≈ the measured 96.1. The step
  takes the same time; it emits one token instead of four.

---

## 4. Ranking

| rank | commit | why | confidence it is the whole 3.3x |
|---|---|---|---|
| **1** | `d3d280e` — the tap gate | only commit in the window that removes the sole producer of the rows the C=1 block reads; `bn_step` is provably 0 in this path; the batched arm on the same image is healthy; the failure signature (drafts made, none accepted) matches a garbage tap buffer exactly | **high** |
| 2 | `180f71c` — guard keyed by drafter | does not create zero acceptance, but converts it into the 0-token arm (before it, MTP accepts on the same slot masked the window — `FgKey.worker/slot` only) | high, as the *detector* |
| 3 | `5f513cf` + `48cbd44` — guards land | `fg_warm_note`/`fg_width_check` are what abort; the arm is only measurable with `FLASH_DRF_WARM=0` | high, as the *mechanism* of the 0 |
| 4 | `b39ac33` — per-slot rings | large refactor, but the C=1 branch keeps `ringd`; would have to be an unnoticed numerics change, and the batched arm contradicts it | low |
| 5 | `8a11c5b` / `3f8d124` — take clamps | touch the caller stride at C>1; at C=1 a take is ≤ k+1 ints | very low |

`180f71c` cannot be the *cause* of zero acceptance: at k=2, `kv = 2`, so `min(kv, BLK-1) = 2 = kv` and the width
check behaves identically; the same for `320fae0`'s `min(kv, 7)`. Neither touches the tap feed.

---

## 5. Bisect procedure

### 5.0 Images we still have (this changes the cost)

`docker images` (read-only inventory, no container started) shows four builds inside the window, and their creation
times pin them to a tree state, because a build takes 10-12 min (`docs/BUILD.md`) and a ccache rebuild 2-4 min:

| image | created | tree at build | position vs the suspects |
|---|---|---|---|
| `qengine:w64-ev2` | 04:03 | `48cbd44` (03:33) | **before** `3f8d124`, `180f71c`, `d3d280e` — i.e. before both the tap gate and the drafter-keyed guard |
| `qengine:w64-cur` | 04:23 | `180f71c` **or** `d3d280e` (04:10/04:11) | ambiguous: a 12-min build started at 04:11 may or may not include the gate line; a ccache rebuild started at 04:19-04:21 does |
| `qengine:w64-sched` | 05:37 | `46b9047` | after |
| `qengine:gate15` | 06:02 | between `46b9047` and `9490058` | after |
| `qengine:w64-r12` | 06:48 | `9490058` ≡ HEAD in `src/` and `server/` | the failing arm |

`qengine:w64-aimd4` (the working build) is gone. Provenance of ev2/cur is inferred from timestamps, not from a
label — verify cheaply before trusting it: the runtime layer copies `server` but not `src`, so the gate line cannot
be grepped out of the image; run the arm and read the acceptance line instead, or rebuild one point.

### 5.1 Phase 0 — free, no build (~12 min of GPU)

Two arms on images that already exist. Same arm both times, guard off — the script of §6, saved as
`bench/w64/dfc1.sh` first (it is the only file the experiment needs):

```
IMG=qengine:w64-ev2 bash bench/w64/dfc1.sh   # expect: healthy — ≈270-320 per-stream, AL ≥ 2.6 of 3 at k=2
IMG=qengine:w64-cur bash bench/w64/dfc1.sh   # expect: broken  — ≈96 per-stream, AL 1.04, accept ≈ 2 %
```

* ev2 healthy **and** cur broken → the regression is in `{3f8d124, 180f71c, d3d280e}`; §3 then names `d3d280e`
  uniquely, and the fix is one line. ev2 healthy alone is already the **missing pre-regression C=1 number at mtp-k 2**.
* ev2 **and** cur both healthy → cur was built before the gate line; this proves nothing about `d3d280e` and phase 1
  (the `180f71c` build) is the first real point.
* ev2 already broken → the break is earlier in the window: go to 5.2 and bisect `5efbbc0..48cbd44` (§2 rows 1-12).

### 5.2 Phase 1 — the minimum number of build points: **1**

```
cd /home/aleksei/Projects/homelab/ai/qengine && git checkout -q 180f71c            # = d3d280e^ , the last tree before the tap gate
docker build -t qengine:bis-180f71c --build-arg VISION=0 --build-arg CUDA_ARCHS=86 \
             --build-arg REVISION=bis-180f71c .             # ~12 min (ccache: 2-4 min if the cache is warm)
IMG=qengine:bis-180f71c bash bench/w64/dfc1.sh
git checkout -q 509d369                                      # leave the tree on HEAD
```

Cost per point: **~12 min build + ~4 min arm** (one 300-token edit reply at c=1, model load ~40 s included), plus
12 s of container teardown. One point settles it if phase 0 is not used.

### 5.3 Phase 2 — a blind bisect, if phase 0/1 do not settle it: **3 points (pruned) / 5 points (blind)**

The window holds 19 code commits, so a blind bisect is `ceil(log2 19) = 5` points. It prunes to **3** because only
four of the 19 can touch the C=1 draft chain at all (§2): `b39ac33` (row 10, rings + `bn_step`),
`5f513cf`/`48cbd44` (rows 11-12, guards — abort only, cannot change acceptance), `180f71c`/`d3d280e` (rows 14-15, the
width clamp and the tap gate). Bracket `[5efbbc0 = good, 509d369 = bad]`, tag convention from
`bench/w64/bisectrun.sh` (`qengine:bis-<sha>`), build command as in §5.2:

| point | build | if **good** | if **bad** |
|---|---|---|---|
| P1 | `b39ac33` (row 10) | break ∈ rows 11-19 → P2 = `48cbd44` (row 12) | break ∈ rows 10-19 → P2 = `180f71c` (row 14) |
| P2 | `48cbd44` or `180f71c` | → P3 = `180f71c` (if P2 = `48cbd44` good) / `d3d280e` (if P2 = `180f71c` bad) | → P3 = `5f513cf` (row 11) / `180f71c` |
| P3 | `180f71c` = `d3d280e`^ — the pair differs by the single tap line | culprit is **`d3d280e`** (or a `d3d280e`+`180f71c` pair) | culprit is `180f71c` (or earlier) — contradicts §3, re-read the diff |

Three points are enough because a guard commit cannot lower acceptance (§4): if `d3d280e^` measures healthy, the
single line is the whole regression, whatever the intermediate guard states did. If `d3d280e^` measures broken,
then §3's mechanism is wrong and the blind 5-point bisect over all 19 rows applies (midpoints `b39ac33`, then
`4c4a983`/`5f513cf`, then `8a11c5b`/`48cbd44`, then `3f8d124`/`180f71c`, then the last pair).

Points already covered by existing images (§5.0): `48cbd44` (ev2), post-`d3d280e` (cur), `46b9047` (sched),
`9490058` (r12) — none of them has to be built.

**Minimum: 1 build (phase 1), or 0 builds (phase 0 + the code argument in §3). Worst case: 5 builds ≈ 80 min** plus
five arms ≈ 20 min.

---

## 6. The one arm that measures the C=1 path in isolation, guard off

Exactly the `g_dfl_nowarm` arm of `bench/w64/last.sh` (the number in the brief), reduced to the C=1 shape. This is
`bench/w64/dfc1.sh` (new file, to be added — it is the only script this experiment needs):

```bash
#!/bin/bash
# DFlash2 C=1 (FLASH_DFLASH_PP=2) in isolation, warm-up guard OFF: the deciding arm of DFLASH2-C1-BISECT.md.
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
IMG=${IMG:-qengine:w64-r12}
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
   --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
D=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors
   --env FLASH_DFLASH_PP=2 --env FLASH_DRF_WARM=0)          # WARM=0: the guard must not turn the number into 0
docker ps --format '{{.Names}}' | grep -E '^qe-w64-' | xargs -r docker rm -f >/dev/null 2>&1; sleep 12
nm=c1_${IMG##*:}; cdir=/tmp/qe-corpus/$nm; rm -rf $cdir; mkdir -p $cdir
python3 $REPO/bench/w64/ab.py --name "$nm" --image "$IMG" --corpus $cdir --port 18160 --temperature 0 --keep \
  --scenarios edit --conc 1 --reqs 2 --max-tokens 300 \
  --args '--max-ctx 400K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${D[@]}" 2>&1 | grep -aE 'edit '
echo '--- acceptance (the discriminating log line):'
docker logs "qe-w64-$nm" 2>&1 | grep -a 'SpecDecoding metrics' | tail -2
docker logs "qe-w64-$nm" 2>&1 | grep -acE 'fatal|check failed' | sed 's/^/fatal lines: /'
docker rm -f "qe-w64-$nm" >/dev/null 2>&1
```

Run it once per candidate image (two images = two arms). MTP is the comparator and is **not** re-measured:
`g_int6`/`g_kf4` on r12 already are the same arm with `FLASH_DFLASH=0` and `--mtp-k 2`.

### The deciding number

**Per-stream tok/s of the `edit, c=1` group** (`per_stream_tok_s` in the arm JSON, printed by `ab.py`), with
`FLASH_DRF_WARM=0`, against MTP measured on the same image at the same `--mtp-k`:

| mtp-k of the arm | broken (no fix) | working build | MTP, same image | PASS line |
|---|---|---|---|---|
| **2** (this script) | 96.1 | not measured at k=2 | **317.4** (`g_int6`, INT6) / 344.6 (`g_kf4`) | **≥ 270 per-stream** and AL ≥ 2.6 of 3 |
| 6 (historical anchor) | ~96 (same bug) | **321.9** (`a_out`, 94.4 % accept) | 376.8 (`a_mtp`) / 476.5 (`dflb_mtp`) | **≥ 300 per-stream** and AL ≥ 3.8 of 7 |

* **Fix** = per-stream ≥ 270 (k=2 arm), i.e. ≥ 2.8x the broken 96.1 and within 15 % of MTP — plus the log line
  `Mean acceptance length ≥ 2.6` (k=2; max 3.0) instead of 1.04.
* **Non-fix** = ≤ 150 per-stream, AL still ≈ 1.0, i.e. drafts made and rejected (1.9 % accept).
* A **0** is never a measurement: it means the guard fired. Read the fatal line — it names the drafter and the
  counts (`… the dflash2 drafter ran 32 steps with N drafts offered and none accepted …`). `N > 0` proves drafts are
  produced and rejected (this bug); `N == 0` would be a different failure (no drafts at all).

Secondary evidence, from the same run: `Accepted: 11 / Drafted: 573` (r12) versus `Accepted: 305 / Drafted: 562,
54.3 %` (batched drafter, r12). Drafts per step (~1.9 at k=2) already prove the block runs.

---

## 7. The fix, once the bisect confirms it (not applied — `src/` is read-only here)

`flash_batch.cuh:700`, restore the producer for the PP C=1 arm while keeping the perf win `d3d280e` was after:

```c
// [w64] the taps are read by the batched drafter (FLASH_DFLASH_BATCH=1) AND by the C=1 PP step, which drafts
// outside the graph from the tap ring (batch_launch, dfl_batch nseg==1). Only MTP-only arms have no reader.
static const int dfl_tap_pp = env_int("FLASH_DFLASH_PP", 0);
if (dfl_ && (dfl_->bn_step || (dfl_tap_pp >= 2 && nseg == 1))) dfl_tap(li, m, 0, m);
```

Cost: the five node inputs per step are written again for `FLASH_DFLASH_PP ≥ 2` only (the perf item that motivated
`d3d280e` is about the default path, `FLASH_DFLASH_PP=0`, where the gate stays). Risk: the tap pass is what the arm
was measured with at `5efbbc0`, so no new code path is introduced. `dfl_->tring` is not cleared per step, so a fix
that lands late in a conversation still reads a few stale rows on the very first step — that is the pre-regression
behaviour and is why the earlier number was 321.9 and not higher.

---

## 8. Residual risks / what would falsify the verdict

1. **Image provenance.** ev2/cur are dated, not labelled. §5.1's outcome is only valid if ev2 really is pre-`d3d280e`;
   if both images are broken, phase 0 is void and phase 1/2 stand on their own.
2. **`bn_step` could be true in the supposedly C=1 arm** if `FLASH_DFLASH_BATCH` leaks into the environment. Check the
   arm's env list in the JSON (`g_dfl_nowarm` has no `FLASH_DFLASH_BATCH`) and, if in doubt, add
   `--env FLASH_DFLASH_BATCH=0`.
3. **The draft count at k=2 is small.** AL can only reach 3.0, so the k=2 PASS line is a ratio to MTP, not to the
   historical 94.4 %. If a strict reproduction of the historical number is wanted, run the same script with
   `--mtp-k 6`/`FLASH_MTP_K=6` (PASS ≥ 300 per-stream, AL ≥ 3.8).
4. **A second, smaller regression could be hiding under the first**: with the tap feed restored the arm should reach
   ≈ 420 per-stream (what the batched drafter does on r12), not 322. If it lands at ~322 exactly, the remainder is the
   known C=1 host protocol (`dfl_bind`/`dfl_catchup` per step), not a new bug.

---

## 9. Sources

* Code at HEAD `509d369`: `src/flash/flash_batch.cuh:688,700,857,940-960,1035-1054,1241-1244`;
  `src/flash/flash_dfl.cuh:30-36,85,763,1010,1068-1082,1183-1191,1224,1523-1586,1606,1761`;
  `src/flash/flash_guards.h:37-45,85-105`; `src/flash/flash_pp.cpp:1293`.
* History: `git log --first-parent 5efbbc0..HEAD`, `git show` of `b39ac33`, `5f513cf`, `48cbd44`, `180f71c`,
  `d3d280e`, `320fae0`.
* Arms: `bench/w64/results/a_out.json`, `a_mtp.json` (w64-aimd4, 23:51), `dflb_mtp.json`, `dflb_c1.json`,
  `dflb_batch.json` (r12, 07:15), `g_dfl_nowarm.json`, `g_int6.json`, `g_kf4.json` (r12, 07:18).
* Cost: `docs/BUILD.md` (full build 10-12 min, ccache rebuild 2-4 min); `docs/REPORT-FINAL-v4.md:205,210` (build
  command, r12 = `9490058`); `bench/w64/bisectrun.sh` (`qengine:bis-<sha>` convention).
* Prior text: `docs/W64.md:625,§8.15,§17.1`, `docs/WIDE64.md` §8.1 (via `git show faeb67e`),
  `docs/DFLASH2-PP-BATCHED.md:566,607,612`, `docs/REVIEW-DFLASH2-PP.md:197`.