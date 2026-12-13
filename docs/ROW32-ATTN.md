# ROW32-ATTN: the 33rd verify row - attention, indexer, KV append (read-only audit)

Angle: qsa_b (k_qsa_prep, k_idx_prep_b, k_idx_score, k_idx_local, k_idx_select, k_qsa_dec,
k_attn_merge, k_qsa_comb2), the kv map (kvmap / kvrb_), IDX_TAIL, and the K/V writes at rpos_[t].
Read-only pass over src/ on 2026-12-14. NOTE: src/flash/flash.cu was dirty in the working tree while I
read it (an uncommitted NT_LAUNCH fix, flash.cu:401-417); line numbers below are from that tree and the
quotes are verbatim. Nothing outside docs/ was written by me.

## 0. Verdict (one paragraph)

Nothing in the attention / indexer / KV-append path is tiled in 32-row groups, and row 32 of a 33-row
step does not reach a single different instruction than row 31: every kernel in qsa_b addresses rows by a
grid index and reads that row's own rpos[t] / rbase[t]. There is no dim3(..., 32) over rows, no
blockDim.y-over-rows, no warp-per-row, no __shfl over t, and the IDX_TAIL ring / MAXP arithmetic is safe
at m = 33 (4 + 33 = 37 entries of 128). Row 32 enters attention ALREADY WRONG: its residual / mixer input
was never computed, because the other ladder - NT_LAUNCH, 8-row tiles capped at 4 tiles = 32 rows - stops
at row 31. The 33-row bug is in the HC (hyper-connection residual) path, not here; the working tree
already carries that fix. This file is therefore (a) the negative result that lets the others stop
looking at attention, (b) the exact arithmetic of what row 32 would read differently, and (c) the
remaining 32-shaped structures to check if a 33-row step is still wrong after the ladder fix.

## 1. Every row-indexed structure of this path, and what row 32 does differently

| kernel | launch | row addressing | per-row input |
|---|---|---|---|
| k_qsa_prep | flash_batch.cuh:583  dim3(nqp + 4, m), 256 thr | threadIdx.x = d, blockIdx.y = t | rpos[t], rbase[t] |
| k_idx_prep_b | flash_batch.cuh:585  nsg blocks, IDX_HD thr | one block per segment, serial row loop | rpos[t], rslot[t], rbase[r0] |
| k_idx_score | flash_batch.cuh:615  dim3((lbmax+255)/256, m) | blockIdx.y = t | rpos[t], rbase[t] |
| k_idx_local / _seg1 | flash_batch.cuh:617-621  m blocks (or dim3(iseg, m)) | blockIdx.x/y = row | rpos[t] |
| k_idx_select | flash_batch.cuh:630  m blocks, 1024 thr | blockIdx.x = t | rpos[t], rbase[t] |
| k_qsa_dec | flash_batch.cuh:641  dim3(NKV, m, dec_split_) | blockIdx.y = t | rpos[t], rbase[t] |
| k_attn_merge / k_qsa_comb2 | dim3(NQ, m) / dim3(ql, m) | blockIdx.y = row | - |

Quotes that settle it (all flash_kernels.cuh unless noted):

    k_qsa_prep:      const int hb = blockIdx.x, t = blockIdx.y, d = threadIdx.x;            (:1745)
                     const int pos = rpos ? rpos[t] : *pos0 + t;                          (:1748)
                     const int row = own_row(p, pos); ...                                  (:1797)
                     (isk ? kc : vc)[((size_t)row * NKV + kvh) * HD + d] = q8b;            (:1843)

    k_idx_prep_b:    for (int tt = 0; tt < rps; tt++) { const int t = r0 + tt; ... }       (flash_batch.cuh:296)
                     tail[(pos & (IDX_TAIL - 1)) * IDX_HD + d] = rk;                        (flash_batch.cuh:301)
                     if ((pos & 3) == 3) { ... for (int i = 0; i < 4; i++) sm += tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d]; ... }  (:304-308)

    k_idx_score:     const int t = blockIdx.y;                                             (:2600)
                     const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;  (:2601)

    k_qsa_dec:       const int kvh = blockIdx.x, t = blockIdx.y, z = blockIdx.z, S0 = gridDim.z;  (:4318)
                     const int pos = rpos ? rpos[t] : *pos0 + t;                          (:4322)
                     nrows_all = owned_upto(p, pos); rc = ...; nit = ns * IDX_R + (nrows_all - rc);   (:4324-4327)

Row 32 differs from row 31 only by pos + 1: one more owned KV row (own_row/owned_upto +1), nit +1, one
more K/V row written into the region at rbase[32] + own_row(pos32). No branch, no tile, no lane mask
depends on the row index, so a 33-row step cannot break a single row here on its own.

Two facts that are often misread as 32-limits, both checked and innocent:

* k_qsa_dec's design comment "Decode / verify attention (m <= 32 rows)" (flash_kernels.cuh:4271) is a
  cost statement (one block per (kv head, row, split)); the row is blockIdx.y, the grid is dim3(NKV, m, S).
* idx_local_threads(m) is 1024 for every m <= MAXM:
      static int idx_local_threads(int rows) { ... return rows > MAXM ? lt : 1024; }   (flash.cu:7451-7454)
  Its comment says "1024 for <= 32 rows, as measured; 512 above", but the code switches at MAXM = 64,
  so a 33-row step keeps the 1024-thread launch. No 32-boundary there.

## 2. MAXP / IDX_TAIL arithmetic for m = 33 against m = 32

    constexpr int IDX_TAIL = 128;  // [w64] a verify writes 4 + MAXP keys past the accepted end (48 at 44
                                   // rows); a power of 2                                   (flash.h:141)
    // ... 32 >= 4 + MAXP keeps every key a pooling reads                                  (flash.h:138-140)
    constexpr int MAXP = 64;   // rows of a deferred-commit forward (verify: 1 + drafts)   (flash.h:248)
    constexpr int MAXM = 64;   // rows of one batched launch (1 anchor + up to 63 drafts)  (flash.h:172)

* Ring capacity vs rows written: a forward writes m raw indexer keys past the accepted end, and a later
  pooling reads 4 consecutive positions (pos-3 .. pos). Keys are lost only when one forward writes more
  than IDX_TAIL - 4 = 124 rows. At m = 32: 4 + 32 = 36; at m = 33: 4 + 33 = 37. Both are <= 128 by a
  factor of 3.4 - the 33-row case does NOT wrap the ring (the historical 4-entry ring did, and the
  constant's own comment records that failure: a rejected row (pos + 4) overwrote the accepted key at pos).
* Row budgets: MAXP = 64 >= 33 and MAXM = 64 >= 33. Every array that is indexed by a row is MAXM-sized:
  rpos_ / rbase_ / rslot_ / bvt_ / bpn_ (flash.h:1511, dalloc MAXM * 4), attn_x_ [MAXM][24*258]
  (flash.h:2335), proj_ [MAXM][projw_] (:2329), gates_ [MAXM][10240] (:2325), psel_ [MAXM][srows_/4]
  (:2189), iscore_ / isel_ [kIdxRows][lbc_] (flash.cu:3897-3898, kIdxRows = 512). 33 fits in all of them.
* The KV region a row writes into is sized by the SLOT, not by the step:
      int kv_len(const Slot& q) const { return std::min(q.cap * period, (int)q.hist.size() + MAXP + 1); }
                                                                        (flash_capi.cpp:1200)
  so 33 rows land inside hist + MAXP + 1 = hist + 65 and never overrun the region.
* The 32 that does exist next door is a SEGMENT cap, not a row cap: constexpr int kMaxSlots = 32
  (flash.h:180), and every per-segment kernel is launched <<<1, 32>>> with
      const int s = threadIdx.x; if (s >= nseg) return;                    (k_accept_b, flash_batch.cuh:326)
  (k_accept_b, k_draft0_b, k_next_b, k_hist_add_b, k_lk_pick_b, k_bmeta_chain). One segment of 33 rows
  is fine; 33 SEQUENCES would be the segment-level twin of the k_bmeta bug (32 slots = exactly full).

## 3. The site that really bites at 32 (outside this path, fix already in the tree)

    // [w64] the ladder used to stop at 4 tiles = 32 rows (the MAXM of that era): with MAXM = 64 every row
    // above the 32nd was left at the previous layer (k_hcu writes x_ only for tok <= 8*NT, so the row's
    // mixer read prefill data). That was invisible while k_bmeta ran 32 threads (row 32 never entered the
    // accept scan); it is the 33-row bug.                                      (flash.cu:402-404, working tree)
    #define NT_LAUNCH(m, KERNEL, GRID, BLOCK, ...)                      \
        do {                                                             \
            const int nt_ = ((m) + 7) / 8;                                \
            ... else if (nt_ == 4) KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__); \
            else if (nt_ == 5) KERNEL<5><<<...>>>   // (added by the uncommitted fix; before: else KERNEL<4>)

The kernels behind the ladder all cover exactly 8 * NT rows and never loop over tiles:

    k_hcd_x<NT>:  __shared__ __align__(16) __half xs[8 * NT][HCDX_LD];              (flash_kernels.cuh:677)
                  const int idx = ... , tok = idx >> 7, kk = (idx & 127) * 2;       (:704, :719)
                  if (n0 < m && tile_ok) { ... P[...] }                            (:762)
    k_hcd<NT>:    act[j] = 8 * j + g < m;  const int tok = act[j] ? 8 * j + g : 0;  (:336-337)
    k_hcd_s<NT>:  for (int j = 0; j < NT; j++) { const int tok = 8 * j + g; ... }  (:480)
    k_hcu<NT>:    __shared__ __align__(16) __half hs[8 * NT][LOWRANK + 8];          (:975)
                  const int dd = ...; const int tok = 8 * j + 2 * t40 + (e & 1); ... rr[j][e] = tok < m ? ...

Call sites on the batched per-layer path (m = 33, hcs branch, FLASH_HCS default 1, FLASH_HCDX default 9):

    if (hcx > 0 && m >= hcx)
        NT_LAUNCH(m, k_hcd_x, dim3(HC * HCD_GPS / HCD_GPW, (HCD_ROWS / 16 + HCDX_TW - 1) / HCDX_TW),
                  32 * HCDX_TW, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);                  (flash.cu:7111-7112)
    else
        NT_LAUNCH(m, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, ...); (flash.cu:7117)
    NT_LAUNCH(m, k_hcu, (HCU_TILES + 7) / 8, 256, w.uq, w.us, hu_, hss_, R_, w.norm, nullptr, x_, xh_, m,
              const_cast<float*>(yp), hh_pf_, rinv_pf_, tpf_p_, tpf_b_);                  (flash.cu:7131)
    (and, without w.uq: NT_LAUNCH(m, k_hcd, ...) at flash.cu:7137/7140 and NT_LAUNCH(m, k_hcu, ...) at :7143)

Why row 32 specifically: m = 33 gives nt_ = (33 + 7) / 8 = 5, the ladder instantiates KERNEL<4>, and 4
tiles cover tok 0 .. 8*4 - 1 = 31. Tile j only ever visits tokens 8*j + g (or 8*j + 2*t4 + b), so rows
32..63 are never computed - the write guards (n0 < m) merely mask, they do not extend the loop. Rows
0..31 are bit-exact; row 32 keeps whatever the previous layer / the prefill left in hcp_, hu_, hss_, x_
and xh_. At m = 32 nt_ = 4 exactly, so the same code is correct - hence the hard 32-row ceiling, and
hence "row index 32 is the first bad one".

Why that shows as wrong TEXT and not as a low accept on the wide step: the accept scan verifies rows
0..rows-2 only - a <= kl = min(rows - 1, lim) = 32, comparing vtok[r0 + a + 1] with otok[r0 + a] (k_accept_b, flash_batch.cuh:320-340) - so the 33rd row's own output is never verified. It is committed:
bacc[s] = r0 + a and then v[0] = otok[bacc[s]] (k_next_b) and bdr[s] = motok[bacc[s]] (k_draft0_b). A
corrupt row 32 therefore commits a corrupt token (parity 0/4) while the wide step still reports accept
1.000, and the 93-to-47 % collapse appears on the steps after it (wrong anchor, wrong history, wrong
lookup drafts). The rows/step ladder (W31 = 32 rows, W32 = 33 rows) is exactly this ladder's edge.

Corroboration inside the same round: the MoE sibling of the ladder was audited and now refuses to run,

    // [w64] the non-grouped kernels tile the rows in 8-row groups with at most 4 tiles: with MAXM = 64 a
    // wide step would silently leave the rows above the 32nd at the previous layer, so refuse it instead
    CHECK(nt <= 4, "FLASH_MOE_G=0 / FLASH_ROUTE=2 MoE paths handle at most 32 rows (m = %d); keep grouped
          "routing", m);                                                        (flash.cu:8507-8509)

Independent confirmation: docs/ROW32-BUG.md (a parallel audit, same tree) names the same N1 site from
the HC side and proposes the m <= 32 / m > 32 split probe reproduced below. My angle reaches it from the
opposite direction: the attention/indexer/KV path has no such ladder, so the row-32 divergence cannot
originate there - it must be inherited from the mixer input.

The HC call sites kept the silent version (no CHECK, no widening), which is how the 32-row ceiling
survived the w64 audit - and why only the metadata fix (k_bmeta 32 -> MAXM threads) made it visible.

## 4. Ranked sites (3) with the exact quote and a one-line probe

### R1 (most likely): the 4-tile NT_LAUNCH ladder, i.e. k_hcu / k_hcd_x never write row 32
    quote:  else KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);        (pre-fix; the fixed ladder is flash.cu:405-417)
            // launch KERNEL<NT> with NT = 8-token tiles of m rows    (flash.cu:401)
    probe:  two lines, cheapest first.
            (a) functional, no ladder edit: in hc_read flip the decode/prefill split so the wide step takes
                the prefill HC kernels, which DO loop over 32-row groups -
                    const bool hcs = hcs_ && w.uq && m <= MAXM;   ->   ... && m <= 32;
                    if (w.uq && m > MAXM)  (next line)            ->   if (w.uq && m > 32)
                If 33 rows then match 32 rows, HC was the only cause. (Same probe as docs/ROW32-BUG.md.)
            (b) loud: add CHECK(nt_ <= 4, "NT ladder: %d rows", (int)(m)); inside NT_LAUNCH - the 33-row
                arm must abort at the first layer, before any attention block runs, while 32 rows passes.
            With the tree's current fix (nt_ up to 8) expect row 32 to become bit-equal to a 32-row run.

### R2: the same ladder's write guards make the failure silent, not loud - poison the per-row buffers
    quote:  if (n0 < m && tile_ok) { float* pb = P + ...; pb[g] = acc[j][0]; pb[g + 8] = acc[j][2]; }
            (k_hcd_x, flash_kernels.cuh:762-768; k_hcu / k_hcd / k_hcd_s have the same shape)
    probe:  in hc_read, cudaMemsetAsync(hcp_ / hu_ / hss_ / x_ / xh_, 0x7f, m * ..., st_) for one step
            (NaNs), then watch for the first row of x_ that stays NaN: that is the first uncomputed row.
            This finds ANY remaining skipped-row site without knowing which kernel it is.

### R3: the segment-level 32 (<<<1, 32>>> + kMaxSlots = 32) - the twin bug, not hit at nseg = 1
    quote:  constexpr int kMaxSlots = 32;  // [w64] slots stay 32: MAXM is the row budget of a launch now,
            // not the slot cap                                            (flash.h:180)
            k_accept_b<<<1, 32, 0, st_>>>(...)                            (flash_batch.cuh:790)
    probe:  FLASH_MAX_SEQS=33 + 2 segments: if the run is allowed, check that segments 32.. are accepted
            (k_accept_b returns for s >= 32 with e[0] untouched) - the count in em_[32] stays 0.

## 5. Checked and cleared (do not spend time here)

* k_idx_score_mma (IT_ROWS = 32, grid ceil(m / 32)) and k_idx_score_t (IS_ROWS = 16) - the only true
  row tiles in the indexer - are PREFILL-only in both paths: batched qsa_b always launches
  k_idx_score<<<dim3((lbmax + 255) / 256, m), 256>>> (flash_batch.cuh:615), and the single-sequence
  path gates the tile kernels with pf_ / mr > 8 (:7694-7700). A verify row never reaches them.
* idx_local_threads switches at MAXM (64), not at 32 (flash.cu:7451-7454).
* IDX_TAIL = 128 with 4-position pooling: safe up to m = 124 (flash.h:138-141); 33 rows is not close.
* psel_ stride: psel_ is MAXM * (srows_ / IDX_R) and the stride used is lbmax = lbc_ = periods * own / 4
  with srows_ = pa * own >= periods * own, so lbc_ <= srows_ / IDX_R: no overrun (KV streaming off in
  the W32 arms anyway).
* k_jobs / k_jobs_p row lists: one lane per row in TWO passes of 32 (for (int r0 = 0; r0 < m; r0 += 32))
  with a per-pass ballot and a running pos0 - correct for m up to 64 (flash_kernels.cuh:5991-6006).
* k_topk_rows<<<m, NE>>> (flash.cu:8467): one block per row, row-complete.
* kv_region / kv_rowp / owned_upto / own_row: pure functions of pos and the plan; row 32 gets row 31 + 1.

## 6. One-line repro for the next arm

    FLASH_GRAPH=0 FLASH_BDUMP=/tmp/p32 <run with 32 rows>    # then the same with 33 rows
    cmp /tmp/p32.r0.s0 /tmp/p32b.r0.s0   # bdump writes the residual of segment 0 after every mixer / MoE

bdump (Worker::bdump, flash_batch.cuh:669) dumps [48][2][rps][10240] floats of R_, so the
first layer/part where row 32 of the 33-row run departs from row 32 of the 32-row run names the kernel.
With the HC ladder as the cause, the divergence must be there already at li = l0, part = 0 - i.e. AFTER
hc_read/hc_write and before anything the attention feeds. If instead the first divergence is at part = 1
(after qsa_b) with part = 0 clean, then and only then is the attention / indexer path worth a second pass.
