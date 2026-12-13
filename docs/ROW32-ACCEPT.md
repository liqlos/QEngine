# ROW32-ACCEPT: the verify/accept path at row index 32

Status: read-only code audit of `src/flash/flash_batch.cuh` — `k_accept_b` and everything it calls — plus a
read-only diff of the recorded arms in `bench/w64/results/`. HEAD `7360f86` (tree contains the audit fix
`5efbbc0`). No build, no run, no GPU job. Tags: **[code]** = read in the source (line given), **[measured]** =
read out of the recorded JSONs of the arms, **[derived]** = follows from the two, not run.

---

## 0. Verdict first

**Nothing in the accept path is 32-bound, and the accept path cannot manufacture the wrong text.** The scan is a
pure comparison of the head's own tokens; when a step with row index 32 runs, it can only *copy* `otok[32]` (row
32's own prediction) into the emit vector — and that copy is the one and only place where row index 32 reaches
the text. A uniquely wrong text at >= 33 rows therefore means `otok[32]` is wrong, i.e. the verify prediction of
row index 32, which is **upstream** of this kernel (trunk attention / KV / head).

The three 32s that exist in this path are all *segment-lane* or *draft-count* bounds, never row bounds:
`k_accept_b<<<1, 32>>>` = 32 **segments** (`nseg <= kMaxSlots = 32`), the plan's `lim` = 32 = rows - 1 (the
number of drafts, so the scan is *supposed* to stop at 32), and the `kMaxGemvW4Tokens` 32/rest split inside the
head GEMV (correct by construction: rows are independent). Every row-indexed object reachable from the accept
path is sized `MAXM = 64`.

---

## 1. How a segment's m-1 drafts are compared

One thread per segment (`s = threadIdx.x`, launch `<<<1, 32, 0, st_>>>`, `:790`), `src/flash/flash_batch.cuh:320-346`:

```c
__global__ void k_accept_b(const int* __restrict__ vtok, int* __restrict__ otok, const int* __restrict__ srow, int nseg,
                           const int* __restrict__ segs, const int* __restrict__ lim, int* __restrict__ svp, int* __restrict__ svh,
                           int* __restrict__ bacc, int* __restrict__ em, const int* __restrict__ fo) { QE_IDLE_PROBE_SITE;
    const int s = threadIdx.x;
    if (s >= nseg) return;
    const int r0 = srow[s], slot = segs[s], kl = min(srow[s + 1] - r0 - 1, lim[s]);
    int a = 0;
    if (fo[r0] >= 0) {
        a = kl;
        for (int i = 0; i <= a; i++) otok[r0 + i] = fo[r0 + i];
    } else
    while (a < kl && vtok[r0 + a + 1] == otok[r0 + a] && otok[r0 + a] != EOS && otok[r0 + a] != EOS + 2) a++;
    if (a > kMaxStepOut - 1) a = kMaxStepOut - 1;
    int* e = em + s * (MAXM + 2);
    e[0] = a + 1;
    for (int i = 0; i <= a; i++) e[1 + i] = otok[r0 + i];
    int h0 = svh[slot * 2], h1 = svh[slot * 2 + 1];
    for (int i = 0; i <= a; i++) { h0 = h1; h1 = vtok[r0 + i]; }
    svh[slot * 2] = h0;
    svh[slot * 2 + 1] = h1;
    svp[slot * 2] += a + 1;
    svp[slot * 2 + 1] = a + 1;
    bacc[s] = r0 + a;
}
```

Semantics [code]:

* `r0 = srow[s]` is the segment's first row (its pending token), `rows-1 = srow[s+1]-r0-1` its draft count,
  `kl = min(rows-1, lim[s])` the most drafts this step may accept. For the 33-row arm: `rows = 33`, `lim = 32` ->
  `kl = 32` (see section 5).
* The comparison is *row a's next input* against *row a's own prediction*: `vtok[r0+a+1]` is the (a+1)-th draft —
  it is the input of row `a+1`, written by `k_bmeta` as `bvt[t] = ... svt[slot*(MAXM+1) + j]` (`:29`) — and
  `otok[r0+a]` is the head's token at row `a`. They must be equal; the scan also stops *at* an EOS token
  (`otok[r0+a] != EOS && ... != EOS+2`), which is how a stop token gets emitted rather than extended.
* `a` = accepted **drafts** (0..kl); the step commits `a+1` tokens (`e[0] = a + 1`).
* The forced branch (`fo[r0] >= 0`) overwrites `otok` and accepts `kl` unconditionally; this arm passes no forced
  rows, so `bseg_h_[kBsegFo + t] = -1` for every row (`batch_launch`, `:867`).

---

## 2. Any structure sized 32, or a 32-bit mask/ballot, on the way?

Audit of every object the kernel touches, plus its callees and the host side that reads its result:

| object | size / width | where | 32? |
|---|---|---|---|
| `k_accept_b` launch | `<<<1, 32>>>` = **32 segment lanes** | `:790` | segments, not rows: `nseg <= kMaxSlots = 32` (`flash.h:180`, clamp `flash_seq.cu:171-178`) |
| `srow` | `MAXM + 1 = 65` ints | `bseg_d_ + 2*MAXM`, `:768` | no — `srow[nseg] = m` is written at `:866` |
| `segs` / `lim` | `MAXM = 64` each | `bseg_h_[i]` / `bseg_h_[MAXM+i]`, `:889` | no |
| `fo` | one per-row flag at `kBsegFo = 4*MAXM + 2` | `flash.h:1505`, `:867` | no |
| `vtok` / `otok` | `MAXM = 64` ints each | `flash_seq.cu:329` (`*q = dalloc(MAXM*4)`) | no |
| `em` / `bem_h_` | stride `MAXM + 2 = 66`, `MAXM*(MAXM+2)` words | `:336`, `flash_seq.cu:334` | no |
| `bacc` / `rpos` / `rbase` / `rslot` / `bvt` | `MAXM = 64` ints | `flash_seq.cu:329` | no |
| `bdr` | `MAXM * MAXM` | `flash_seq.cu:330`, `k_next_b` `:364` | no |
| `svt` per slot | `MAXM + 1 = 65` | `flash_seq.cu:313`, `k_next_b` `:362` | no |
| commit clamp | `kMaxStepOut = 64` | `:335`, `flash.h:174` | no |
| rows per launch | `MAXM = 64` / `MAXP = 64` | `flash.h:172,248` | no |
| per-slot output stride | 64 ints | `out[i * 64 + j]`, `:1182` | no |
| NF row mask | **64-bit** `unsigned long long rmask`, `off < 64` | `flash_pp.cpp:1249-1250` | no (33 `lim` -> 33 bits) |
| ballots in `k_lk_scan_b` / `k_lk_scan_c_b` | `__shfl_xor_sync(0xffffffffu, key, ...)` over a **64-bit** `(len << 32) \| j` key | `:392-401`, `:421-431` | no — warp reduction over *history positions*, not rows |
| `pen_commit_b` (sampling only) | `<<<1, 64>>>`, ring `kPenRing = 128` | `sample.cu:579-581`, `sample.cuh:15` | no; and not reached at temperature 0 (`bsamp_` false, `:791`) |
| head GEMV split | `if (m > kMaxGemvW4Tokens) { 32 rows; m - 32 rows; }` | `gemv.cu:1967-1970` | a row *split*; each call is row-correct (`reduce_store_nt` gates every store on `n0 < m`, `gemv.cu:114-135`) |
| argmax / head4r | `argmax_final_kernel<<<1, m > 32 ? 64 : 32>>>`; `h4_pick_kernel<<<1, 64>>>` with `r = threadIdx.x; if (r >= m) return;` | `ops.cu:2492`, `head4r.cu:281-284` | no — one thread per row, 64 lanes for 33 rows |

So: **no 32-sized row-indexed array, no 32-bit per-row mask, no 32-lane ballot over rows anywhere in the accept
path.** The `<<<1, 32>>>` launches (`k_accept_b`, `k_draft0_b` `:794`, `k_next_b` `:800`, `k_hist_add_b` `:815`,
`k_lk_pick_b` `:825`) are segment lanes, and they are exactly large enough because `kMaxSlots = 32`
(`flash.h:180`: "[w64] slots stay 32: MAXM is the row budget of a launch now, not the slot cap"). That is a
latent trap (raising `FLASH_MAX_SEQS` past 32 would silently drop segments) but the arm runs `nseg = 1`.

---

## 3. What happens at row index 32 exactly

For a segment of 33 rows the kernel touches row 32 in exactly three places [code]:

1. **the compare at `a = 31`**: `vtok[r0 + 32] == otok[r0 + 31]` — the last pair the loop can test. Row 32's
   *token* (the 32nd draft, `bvt[32]`) is read here, and row 31's *prediction*.
2. **the loop bound `a < kl`** with `kl = 32`: the loop exits with `a = 32` after a fully accepted run. Row 32 is
   verified but **never accepted** — the last verified row is by design the carrier of the next pending token
   (`:334`: "The token of the last verified row then rides as the next pending token, as after any other step.").
3. **`e[1 + 32] = otok[r0 + 32]`** (`:338`): when all 32 drafts pass, the 33rd committed token is row 32's own
   prediction — the *bonus* token. This is the only array index 32 the accept path writes into the text:
   `batch_finish` copies it out (`:1182`: `for (int j = 0; j < e[0]; j++) out[i * 64 + j] = e[1 + j];`), and
   `k_next_b` makes it the next step's pending token (`:363`: `v[0] = otok[bacc[s]]` with `bacc = r0 + 32`).
   `k_hist_add_b` (`:370-380`) appends the same 33 tokens to the slot's lookup history, so a bad token at index 32
   poisons the next lookup as well.

Nothing else reaches row 32. A 32-row step (the W31 arm, `lim = 31`, `kl = 31`) never executes line 3 with index
32: `a <= 31`, so the last emitted token is `otok[31]`. **That is the whole threshold.**

---

## 4. How the accepted count `a` becomes em / next-step state

[code] `k_accept_b`, then its consumers:

* `e[0] = a + 1` (count, 1..33 here) and `e[1 + i] = otok[r0 + i]` for `i <= a` — the emitted tokens.
* `svh[slot*2..+1]` = the (h0, h1) history pair, advanced over `vtok[r0 .. r0+a]`; identical to the
  single-sequence `k_accept` (`flash_kernels.cuh:7133`), so this is not a batched-only difference.
* `svp[slot*2] += a + 1` (the next step's row-0 position) and `svp[slot*2+1] = a + 1` (pending commit rows).
* `bacc[s] = r0 + a` -> `k_draft0_b`: `bdr[s] = motok[bacc[s]]` (`:355`) and `k_next_b`: `v[0] = otok[bacc[s]]`
  (`:363`), `v[1+i] = bdr[i*MAXM + s]` for the plan's `k` (`:364`; `k = bk_ = 2` in this arm).
* `batch_finish` (`:1178-1184`): `cnt[i] = e[0]`, `out[i*64 + j] = e[1+j]`, `svpos_[slot] += e[0]`,
  `set_slot_prev_m(slot, e[0])`, and `blk_got_[i] = e[MAXM + 1]` — the lookup-draft telemetry that sizes the *next*
  step's plan.
* `ppb_apply` (`flash_capi.cpp:818-824`): `q.hist.push_back(q.pending)`,
  `for (int x = 0; x + 1 < m; x++) q.hist.push_back(t.toks[at + x]); q.pending = t.toks[at + m - 1];`
  — the driver's history takes `otok[0..a-1]` and the pending token becomes `otok[a]`; `q.bhist` advances by the
  same count.
* `pen_commit_b` only when per-slot sampling is on (`bsamp_`, `:791`); the greedy arm never reaches it.

All of it is `MAXM = 64`-clean. The accept path is a faithful transcription of the model's own decision; it has no
room to invent a token.

---

## 5. Can the plan's `lim` cut the scan before row 32?

**Not at `nrun = 1`, and the 33-row shape only exists at `nrun = 1`.** [code]

* `brows` (`flash_capi.cpp:8385-8386`): `lim = L; return 1 + std::max(kb, L);` — rows and limit come from the
  *same* `L` (the long-lookup draft count), so `lim = rows - 1` by construction.
* `bg_task` (`flash_pp.cpp:1158-1160`): `const lkb::SegRows sr = lkb::seg_rows(b.rows, b.rem, bk_, MAXP);` and
  `lkb::seg_rows` (`lk_budget.h:237-242`):
  `const int r0 = want_rows > 0 ? want_rows : k + 1; const int remcap = rem > 0 ? rem - 1 : (1 << 20);`
  `const int cr = std::max(std::min(r0, std::min(maxp, remcap + 1)), k + 1); return {cr, std::min(cr - 1, remcap)};`
  -> for `want_rows = 33`, big `rem`, `maxp = 64`: `{33, 32}`.
* the row-budget cap `lkb::cap(MAXM, nrun, kb)` (`lk_budget.h:72-78`) is applied before the plan
  (`flash_capi.cpp:8364-8369`): `rest = 64 - (n-1)*3 - 1`, `share = (64 - (n-1)*3) / n`; `n = 1 -> 63`,
  `n = 2 -> 30`, `n = 3 -> 19`. **So `L >= 32` (and therefore a 33-row step) is reachable only with one segment in
  flight** — exactly the c = 1 arm. At c >= 2 the same bug is structurally unreachable, which is why it took a
  single-request arm to see it.
* the `MAXM` fit in `bg_task` (`:1163-1174`) and `brows_fit` (`lkb::fit`, `:8389-8399`) only trigger past 64 rows
  in all; `room = min(remain - 1, ctx - hist - 2)` is ~350 at the first wide step of a 400-token reply.

So at the first wide step: `rows = 33`, `lim = 32`, `kl = min(33 - 0 - 1, 32) = 32` — the scan is **not** cut
before row 32; it is cut *at* 32 by design (row 32 is the next pending token). Had the arm asked for
`FLASH_BLK_LMAX = 31`, the plan is 32 rows, `lim = 31`, and row index 32 is never read — that is the W31 arm.

The only way the plan silently drops back to 3 rows is the `brows` guard block (`:8294-8304`):
`if (... || q.blk <= kb || q.nolk || q.bhist != (int)q.hist.size() + 1) return kb + 1;` plus the `draft_rows`
rounding (`:8377`). That is what the corrupted arm *does after* its first bad step (`rows/step = 11.38` against
28.38), i.e. a consequence of a wrong history, not a cause of wrong text.

---

## 6. The single line

**Nothing here is wrong; the bug is upstream.** The line that carries the fault into the text is

```c
    for (int i = 0; i <= a; i++) e[1 + i] = otok[r0 + i];        // flash_batch.cuh:338
```

— but it is a *copy*, not a decision. With `a = kl = 32` it copies `otok[32]`, the prediction of row index 32, and
that prediction is what the >= 33-row verify pass gets wrong (trunk attention / KV / row metadata for row 32 — not
this kernel, and no longer `k_bmeta`: `k_bmeta<<<1, MAXM>>>` writes all 64 rows, `:773`).

Evidence for the "row 32's own prediction" reading [measured, read-only diff of
`bench/w64/results/{m31,m32,m40}.json`]:

* W31 (32 rows) is byte-identical to the reference in 4/4 requests; tok/s 1025.56 / 1027.94 / 1103.81 / 1101.86.
* W32 (33 rows): the **first divergence is at character 149 in all four requests** — the same token index — and
  W40 (41 rows) diverges at exactly the **same character with the same corrupted text** (m32 vs m40 identical up
  to 1318 / 866 / 1288 / 802 characters). The prefix is `if not ` -> the next emitted token is junk
  (`if not攻r:`, `if not, limit:`), after which the copy resumes. 149 chars ~ 38 tokens at ~3.9 chars/token,
  i.e. the 33rd token of the reply's first wide step (row index 32 of that step).
* A wide step emits `e[1+i] = otok[i]` in row order, so the **33rd token of any step that accepts 32 drafts is
  `otok[32]`** — the first row above the 32-row mark. W32 and W40 corrupt at the same character exactly because
  that token is row index 32 in both: the arms differ only in the rows *past* it.
* tok/s for the same requests: W32 466.05 / 558.82 / 657.81 / 480.23 — the collapse (`rows/step` 11.38,
  `accept 0.466`) is the tail: the junk token at index 32 enters the lookup history via `k_hist_add_b`, the next
  match breaks, and the plan falls back to `kb + 1 = 3` rows.

Corollary for `docs/W32-COLLAPSE.md`: its section 2 ("no 32-row cutoff in the accept") is confirmed and can be
strengthened to "no 32-row structure reachable from the accept path at all"; but its section 3 argument ("the
accepted tokens are the model's own argmax, so KV/logit corruption past row 32 would change the text, not just
the rate — the text is byte-identical to W16") measured the **32-row** arm. At >= 33 rows the text *is* wrong
precisely because the 33rd row's prediction is the first token past the mark, and the accept path dutifully emits
it.

---

## 7. The one-line probe

Add after the scan (before the `kMaxStepOut` clamp), run `FLASH_BLK_LMAX=32`, greedy, c=1, and read the container
log:

```c
if (r0 < 40) printf("[acc] s=%d r0=%d kl=%d a=%d mism=%d pair=(vtok[%d]=%d, otok[%d]=%d) e0=%d e_last=otok[%d]=%d\n",
                    s, r0, kl, a, a < kl ? a : -1, a < kl ? r0 + a + 1 : -1, a < kl ? vtok[r0 + a + 1] : -1,
                    r0 + a, otok[r0 + a], a + 1, r0 + a, otok[r0 + a]);
```

One line per step, first 40 rows (segments whose `r0 < 40`). Per-row pairs, if wanted:
`for (int i = 0; i < kl && i < 40; i++) printf("[pair] s=%d row=%d i=%d vtok=%d otok=%d %s\n", s, r0 + i + 1, i, vtok[r0 + i + 1], otok[r0 + i], vtok[r0 + i + 1] == otok[r0 + i] ? "ok" : "MISMATCH");`
— a 400-token reply stays well inside the default device-printf FIFO. The kernel is captured into a CUDA graph
(`FLASH_GRAPH=1`): the printf fires on every graph replay too, so no need to disable graphs.

How to read it:

* first 33-row step prints `kl=32 a=32 e0=33` and every pair `ok` -> the scan is proven clean, and the 33rd
  emitted token (`e_last = otok[r0+32] = out[32]`) is the token that first breaks the reference text. The fault is
  the verify prediction of row index 32, upstream. **This is what the recorded arms predict.**
* first 33-row step prints `a < 32` -> the scan is rejecting drafts starting at row `a+1`, i.e. `vtok[r0+a+1]`
  (the draft) or `otok[r0+a]` (the row's prediction) is wrong at or below index 32; the `MISMATCH` line names the
  row and the pair, and the follow-up is the drafts (`svt_`/`k_lk_pick_b`) or that row's logits, not the accept
  bookkeeping.
* `a = 32` but `e_last` matches the reference continuation -> no corruption at this step: keep the print on and
  find the step where `e_last` first differs from the reference reply (that is the step whose row-32 prediction is
  bad).

---

## Appendix: line references

* `src/flash/flash_batch.cuh` — 13-30 `k_bmeta` (row metadata, `bvt[t] = svt[slot*(MAXM+1)+j]`); 314-346
  `k_accept_b`; 335 `kMaxStepOut` clamp; 336-338 `em` layout and `e[1+i] = otok[r0+i]`; 339-342 `svh`; 343-344
  `svp`; 345 `bacc`; 354-355 `k_draft0_b`; 358-365 `k_next_b`; 370-380 `k_hist_add_b`; 439-473 `k_lk_pick_b`;
  765-830 `batch_body`; 771-773 `k_bmeta<<<1, MAXM>>>`; 790 `k_accept_b<<<1, 32>>>`; 791 `pen_commit_b`;
  794/800/815/825 the other `<<<1, 32>>>` launches; 849-868 rows / lim / forced setup; 889 `bseg`; 1145-1197
  `batch_finish` (1178-1184 the `em` host side).
* `src/flash/flash.h` — 172 `MAXM = 64`; 174 `kMaxStepOut = 64`; 180 `kMaxSlots = 32`; 248 `MAXP = 64`; 1502-1505
  `kBseg*`; 1509-1519 the accept-path buffers.
* `src/flash/flash_seq.cu` — 171-178 slot clamp; 313-336 allocations.
* `src/lk_budget.h` — 72-78 `cap`; 82-89 `draft_rows`; 237-242 `seg_rows`.
* `src/flash/flash_capi.cpp` — 812-862 `ppb_apply`; 8282-8387 `brows` (8385-8386 rows/lim, 8364-8369 the `cap`);
  8389-8399 `brows_fit`.
* `src/flash/flash_pp.cpp` — 1139-1261 `bg_task` (1156-1160 `seg_rows`, 1163-1174 the `MAXM` fit, 1201
  `batch_launch`, 1235-1256 the per-slot accounting, 1249-1250 the 64-bit NF mask).
* `src/kernels/sample.cu` — 254-268 `pen_commit_dev`; 553-561 `pen_commit_b_kernel`; 579-581 its launch.
* `src/kernels/head4r.cu` — 281-300 `h4_pick_kernel` (one thread per row, 64); 365-380 `h4_select` (grid `m`).
* `src/kernels/ops.cu` — 2492 `argmax_final_kernel<<<1, m > 32 ? 64 : 32>>>`.
* `src/kernels/gemv.cu` — 1967-1970 the 32/rest split of `gemv_w4`; 88-136 `reduce_store_nt` (row-gated stores).
