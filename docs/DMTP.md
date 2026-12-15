# DMTP for the flash engine: mechanism, insertion point, patch, arms

Lines: `src/flash/*` as of 2026-12-14 03:14 (tree dirty: `git status` shows M on flash_batch.cuh, flash_dfl.cuh,
flash_kernels.cuh, flash_pp.cpp). Owner impl-dmtp. Tree `/home/aleksei/Projects/homelab/ai/qengine` @ b3ff5e8, read-only on src/; the diff is a **proposal**. arXiv 2611.37561
(27.11.2026); ckpt `Piggy12/Qwen4-35B-A3B-dmtp` (359M, apache-2.0, 717 MB BF16, base Qwen4-35B-A3B = our size class).

**Verdict.** (1) The mechanism fits our block with no new drafter kernel: the 8-row pass is unchanged, the seed is one
`x[1] +=` kernel and scored rows 7 -> 6 (T1 takes the freed slot). (2) A **pipelined step already runs the MTP head every
step** (`flash_batch.cuh:795-796`), so h_MTP (`x_` after `hc_read(mtp_mixer_,..)`, `:758`) and T1 (`k_draft0_b:794`) are
computed and thrown away: on PP the seed costs ~10 us/step, the tok/s gate is free and only acceptance is open.
(3) **The checkpoint's own block cannot load** today: `mtp_prefix_conditioner.*` is a 3-tensor drop-in, the block is a
newer revision (head 256, FFN 512, hyper-connections, output gate, MRoPE 0.25, non-causal, taps 0/10/20/30/39) - phase 2.

## 1 Mechanism (paper + ckpt config/README, both read)

MTP proposes the first token T1; the block is then conditioned on it. Input `[A, T1, MASK x6]` (`known_prefix_tokens: 2`,
`mtp_t1_input_slot: 1`, `mtp_drop_anchor: false`), 6 scored rows (`scored_query_slots: [1..6]`), one frozen rank-256 residual:
`E(T1) <- E(T1) + W_up . W_down . RMSNorm(h_MTP)`, rank 256, eps 1e-6. A, the MASK embeddings and the target tap
path are untouched; the chain is `[A, T1, d2..d7]` = 7 tokens (1 MTP + 6 block). Reported +35.64 % accepted length over
DFlash2 on long context, +17.10..23.75 % throughput over DFlash, macro 3.5528 (GSM8K 4.62, MATH500 4.34, Alpaca 2.62);
ablation: the MTP first token carries most of the gain, the hidden residual the rest.

## 2 Our insertion points (file:line)

| what | where |
|---|---|
| the drafter's **first hidden state** | `flash_dfl.cuh:1278-1279` (`dfl_block`): `k_set_tok` (`:520`) writes `tok[0]=anchor, tok[1..7]=MASKTOK`; `k_emb_block` (`:524`) writes `d.x[t] = emb(tok[t])`, fp32 [BLK][DH] |
| **h_MTP at T1** | the MTP head's post-mixer hidden of the accepted row = the lm_head's input: `x_` right after
| | `hc_read(mtp_mixer_, m, false)` - `flash.cu:9368` (single), `flash_batch.cuh:758` (batched) |
| T1 (the token) | `head(m, out, true)` on that `x_` (`flash.cu:9371`); batched `k_draft0_b:797` |
| which row | **accepted**: single `acc_` (`k_accept`, `flash_kernels.cuh:7139`); batched `bacc_[s] = srow[s]+a` (`:345`), position `svp_[2*slot]` = the anchor |
| the chain slot that becomes T1 | `k_dfl_next_b`: `v[1+i] = dr[i]`, `dr = d.tok+1` (`flash_dfl.cuh:1575`) - so
| | **`d.tok[1]` is the free slot**; `[A,T1,d2..d7]` assembles with no change downstream |

So the object DMTP wants is `x_` row `bacc_[0]` of the batched MTP pass: 2048 BF16, already in the lm_head's space, the
same buffer T1 came from - nothing to recompute. On the single-sequence/TP path a DFlash step calls only `dfl_mtpkv`
(`flash.cu:12297-12300`), so no MTP hidden exists there: this patch seeds the **batched** step only (PP=2 c=1 takes it with
`FLASH_DFLASH_PP=1`); patch 1b for TP = a 1-row MTP pass (`k_mtp_prep` with an acc-indexed row + `qsa`/`moe`/mixer).

## 3 The patch (4 files, ~95 changed lines)

`FLASH_DMTP=1`; the adapter comes from the drafter file or, with `FLASH_DMTP_MODEL`, from that file (how the piggy12
conditioner is read without its block). Tensors missing -> one log line, `dmtp_on_` false, the block runs as today
(off is the zero-init case, no separate zero path).

```diff
--- a/src/flash/flash.h
+++ b/src/flash/flash.h
@@ -2243,11 +2243,20 @@ private:
-    void dfl_load(const SafeTensors& st);
+    void dfl_load(const SafeTensors& st, const SafeTensors* cst = nullptr);  // [dmtp] cst: FLASH_DMTP_MODEL
     // block of anchor[acc ? *acc : 0] at *pos -> drafts in tok[1..7], [q4-dfl-adapt] step length in tok[8]
-    void dfl_block(const int* anchor, const int* acc, const int* pos, int* em = nullptr);
+    // [dmtp] t1: MTP's first token (device int). With dmtp_on_ && t1 the block runs its 8-row pass with T1 at row 1
+    // and scores 6 rows (drafts -> tok[2..7]); the chain [anchor, T1, d1..d6] is the same 7 rows as before
+    void dfl_block(const int* anchor, const int* acc, const int* pos, int* em = nullptr, const int* t1 = nullptr);
+    // [dmtp] FLASH_DMTP=1: the accepted row's MTP hidden (the lm_head's input) -> dmtp_h_, source of the T1 seed
+    bool dmtp_on_ = false;   // the rank-256 conditioner is loaded (dfl_load) and FLASH_DMTP=1
+    bf16* dmtp_h_ = nullptr; // [H] h_MTP of the accepted row (set in mtp_core / mtp_core_b, row = *rowp)
+    void dmtp_hook(const bf16* x, const int* rowp);

--- a/src/flash/flash.cu
+++ b/src/flash/flash.cu
@@ -2062,7 +2062,11 @@
                 SafeTensors dst;
                 dst.open(f);
-                dfl_load(dst);
+                // [dmtp] the conditioner may live in its own file (the DMTP ckpt), the block weights here
+                SafeTensors cs;
+                const char* dfp = env_str("FLASH_DMTP_MODEL");
+                const bool dcst = env_int("FLASH_DMTP", 0) != 0 && dfp && *dfp;
+                if (dcst) cs.open(dfp);
+                dfl_load(dst, dcst ? &cs : nullptr);
@@ -9366,6 +9370,7 @@ void Worker::mtp_core(int m, bool chain, const int* toks, int* out, const int* last_row)
     R_ = Rt;  R2_ = Rt2;
     hc_read(mtp_mixer_, m, false);
+    if (dmtp_on_ && !chain) dmtp_hook(x_, last_row);  // [dmtp] h_MTP of the accepted row (patch 1b: the TP path)
     head(m, out, true);

--- a/src/flash/flash_batch.cuh
+++ b/src/flash/flash_batch.cuh
@@ -757,6 +757,7 @@ void Worker::mtp_core_b(...)
     R_ = Rt;  R2_ = Rt2;
     head(m, out, true);
+    if (dmtp_on_ && !chain) dmtp_hook(x_, bacc_);  // [dmtp] bacc_[0] = the accepted row of segment 0 (absolute)
     KCHK("mtp_core_b");

--- a/src/flash/flash_dfl.cuh
+++ b/src/flash/flash_dfl.cuh
@@ -524,6 +524,34 @@ __global__ void k_emb_block(...)
     for (int d = threadIdx.x; d < DH; d += blockDim.x) x[(size_t)t * DH + d] = __bfloat162float(e[d]);
 }
+// [dmtp] block tokens: tok[0] = anchor, tok[1] = T1 (known prefix), tok[2..7] = mask
+__global__ void k_set_tok_dmtp(int* __restrict__ tok, const int* __restrict__ anchor, const int* __restrict__ acc,
+                               const int* __restrict__ t1) { QE_IDLE_PROBE_SITE;
+    const int i = threadIdx.x;
+    if (i < BLK) tok[i] = i == 0 ? anchor[acc ? *acc : 0] : i == 1 ? *t1 : MASKTOK;
+}
+// [dmtp] h_MTP (bf16 [H]) of row *rowp of x_ -> dmtp_h_ (one row, 4 KB)
+__global__ void k_dmtp_h(bf16* __restrict__ h, const bf16* __restrict__ x, const int* __restrict__ rowp) { QE_IDLE_PROBE_SITE;
+    const bf16* r = x + (size_t)(rowp ? *rowp : 0) * H;
+    for (int d = threadIdx.x; d < H; d += blockDim.x) h[d] = r[d];
+}
+// [dmtp] x[1] += W_up W_down RMSNorm(h_MTP): rank 256, no SiLU, eps 1e-6, plain gamma, BF16 weights [n][k] as in
+// the safetensors file. One block, ~10 us (0.2 % of a 5-7 ms step).
+__global__ void __launch_bounds__(256) k_dmtp_seed(float* __restrict__ x, const bf16* __restrict__ h,
+        const bf16* __restrict__ nw, const bf16* __restrict__ wd, const bf16* __restrict__ wu) { QE_IDLE_PROBE_SITE;
+    __shared__ float sh[8], hn[DH], r[RANK];
+    __shared__ float sh[8], hn[DH], r[RANK];
+    const int t = threadIdx.x;  float ss = 0.f;
+    for (int d = t; d < DH; d += 256) { const float v = __bfloat162float(h[d]); hn[d] = v; ss += v * v; }
+    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
+    if ((t & 31) == 0) sh[t >> 5] = ss;  __syncthreads();
+    float tot = 0.f;  for (int i = 0; i < 8; i++) tot += sh[i];  const float inv = rsqrtf(tot / DH + 1e-6f);
+    if (t < RANK) {  // W_down 256x2048
+        const bf16* w = wd + (size_t)t * DH;  float a = 0.f;
+        for (int d = 0; d < DH; d++) a += __bfloat162float(w[d]) * hn[d] * inv * __bfloat162float(nw[d]);  r[t] = a;
+    }
+    __syncthreads();
+    for (int d = t; d < DH; d += 256) {  // W_up 2048x256 into the T1 slot (block row 1)
+        const bf16* w = wu + (size_t)d * RANK;  float a = 0.f;
+        for (int j = 0; j < RANK; j++) a += __bfloat162float(w[j]) * r[j];  x[(size_t)DH + d] += a;
+    }
+void Worker::dmtp_hook(const bf16* x, const int* rowp) { if (dmtp_h_) k_dmtp_h<<<1, 256, 0, st_>>>(dmtp_h_, x, rowp); }
@@ -752,6 +780,8 @@ struct Worker::Dfl {
     W16 selh;
+    // [dmtp] frozen rank-256 residual of h_MTP into the T1 slot (mtp_prefix_conditioner.*)
+    bf16 *dmtp_nw = nullptr, *dmtp_wd = nullptr, *dmtp_wu = nullptr; int dmtp_on = 0;
     bf16 *hn, *norm;
@@ -1043,2 +1073,3 @@ struct Worker::Dfl {  // dfl_load
-        d->tok = (int*)dfl_alloc((BLK + 1) * 4);  // (word BLK: [q4-dfl-adapt] the step length)
+        // [dmtp] (BLK + 2) * 4: with the seed, k_select's length word lands at tokens[BLK] of tk = d.tok + 1
+        d->tok = (int*)dfl_alloc((BLK + 2) * 4);  // (word BLK: [q4-dfl-adapt] the step length)
@@ -1270,6 +1301,10 @@ void Worker::dfl_block(const int* anchor, const int* acc, const int* pos, int* em) {
     Dfl& d = *dfl_;  cudaStream_t st = st_;
-    k_set_tok<<<1, 32, 0, st>>>(d.tok, anchor, acc);
+    // [dmtp] T1 at row 1 (known prefix), 6 scored rows, chain [anchor, T1, d1..d6]; unseeded: exactly as before
+    const bool dmtp = d.dmtp_on && t1;  const int nd = dmtp ? ND - 1 : ND;  int* const tk = dmtp ? d.tok + 1 : d.tok;
+    if (dmtp) k_set_tok_dmtp<<<1, 32, 0, st>>>(d.tok, anchor, acc, t1);
+    else k_set_tok<<<1, 32, 0, st>>>(d.tok, anchor, acc);
     k_emb_block<<<BLK, 256, 0, st>>>(embed_, d.tok, d.x);
+    if (dmtp) k_dmtp_seed<<<1, 256, 0, st>>>(d.x, dmtp_h_, d.dmtp_nw, d.dmtp_wd, d.dmtp_wu);  // [dmtp] the seed
@@ -1303,17 +1338,17 @@ (the scoring block: every ND -> nd and every d.tok -> tk)
-    k_rms<<<ND, RMS_T, 0, st>>>(d.x + DH, DH, d.norm, d.hid);  // rows 1..7
-    if (d.head4.q) gemv_w4(d.head4, d.hid, DH, d.logits, d.head.n, ND, st);
-    else gemv_w8(d.head, d.hid, DH, d.logits, d.head.n, ND, st);
+    k_rms<<<nd, RMS_T, 0, st>>>(d.x + DH, DH, d.norm, d.hid);  // rows 1..nd
+    if (d.head4.q) gemv_w4(d.head4, d.hid, DH, d.logits, d.head.n, nd, st);
+    else gemv_w8(d.head, d.hid, DH, d.logits, d.head.n, nd, st);
-    k_topk_chunk<<<dim3(ND, nc), 256, 0, st>>>(d.logits, d.head.n, d.hreal, d.hmap, d.tk);
+    k_topk_chunk<<<dim3(nd, nc), 256, 0, st>>>(d.logits, d.head.n, d.hreal, d.hmap, d.tk);  // (k_topk_merge<1|4|8>: grids
+    //  and the d.tk / d.pairs / d.unary / d.hp / d.cand offsets likewise ND -> nd; the buffers are sized for ND rows)
-        allgather_small(d.pairs, ND * DTOPK * 2, d.pairs_all, comm_, p_.rank, ctr_, st);
+        allgather_small(d.pairs, nd * DTOPK * 2, d.pairs_all, comm_, p_.rank, ctr_, st);
-    k_topk_merge<1><<<ND, 256, 0, st>>>(g, p_.ngpu, 1, ND, nullptr, d.unary, d.cand);
+    k_topk_merge<1><<<nd, 256, 0, st>>>(g, p_.ngpu, 1, ND, nullptr, d.unary, d.cand);  // (gstride ND = rank stride)
-    gemv_w16(d.selh, d.hid, DH, d.hp, RANK, ND, st);
+    gemv_w16(d.selh, d.hid, DH, d.hp, RANK, nd, st);
-    k_cb_fetch<<<1 + 2 * ND * DTOPK, 32, 0, st>>>(d.pred_cb, d.succ_cb, d.tok, d.cand, ND * DTOPK, d.pc, d.sc, VOCAB);
-    k_select<<<1, 256, 0, st>>>(d.unary, d.cand, d.hp, d.pc, d.sc, ND, d.tok, VOCAB, d.conf, d.ad);
+    k_cb_fetch<<<1 + 2 * nd * DTOPK, 32, 0, st>>>(d.pred_cb, d.succ_cb, tk, d.cand, nd * DTOPK, d.pc, d.sc, VOCAB);
+    k_select<<<1, 256, 0, st>>>(d.unary, d.cand, d.hp, d.pc, d.sc, nd, tk, VOCAB, d.conf, d.ad);  // tk[1..6]=d.tok[2..7]
@@ -1573,2 +1608,3 @@ void Worker::dfl_batch(...) {  // (nseg == 1)
-    dfl_block(otok_, bacc_, svp_ + 2 * slot, nullptr);
+    dfl_block(otok_, bacc_, svp_ + 2 * slot, nullptr, dfl_->dmtp_on ? bdr_ + slot : nullptr);  // [dmtp] T1 from the MTP draft
     k_dfl_next_b<<<1, 32, 0, st_>>>(svt_, otok_, bacc_, dfl_->tok + 1, kd, nseg, segs);  // (unchanged: tok[1] = T1)
```

Notes: the `bd_step` multi-segment branch keeps `nullptr` (single conversation only); `em` / adaptive length untouched, a batched step passes `em = nullptr` so `kd` keeps the plan's value - 7 rows, as today.

## 4 Loader

Exact tensor names, read from the checkpoint's safetensors header (range request on `model.safetensors`):

| tensor | dtype | shape | bytes |
|---|---|---|---|
| `mtp_prefix_conditioner.norm.weight` | BF16 | [2048] | 4096 |
| `mtp_prefix_conditioner.down_proj.weight` | BF16 | [256, 2048] | 1048576 |
| `mtp_prefix_conditioner.proj.weight` | BF16 | [2048, 256] | 1048576 |

(`proj` is W_up; `dflash.t1_residual.*` in the mcore naming, `hf_residual_prefix` in config.json.) In `dfl_load` after
the codebooks (`flash_dfl.cuh:952` area): `c.has(...)` -> three `dfl_alloc` + `memcpy`, `d->dmtp_on = 1`, `dmtp_h_ = bb(H)`,
shapes checked as in the patch; a missing tensor is **not** fatal (one `fprintf`, unseeded). 2.1 MB/card.

**The checkpoint's block weights do not load into our drafter.** First failure: `st.get("norm.weight")`
(`flash_dfl.cuh:911`) - the DMTP ckpt has `hc_mixer.*` instead. Delta (ours -> DMTP): `norm.weight` ->
`hc_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}`; `layers.N.input_layernorm/post_attention_layernorm`
-> `layers.N.{attn_hc,mlp_hc}.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}`; new
`layers.N.self_attn.output_gate_proj.weight` [4096,2048]; head_dim 128->256 (`q_proj` [4096,2048], `k/v` [512,2048],
`o_proj` [2048,4096], `q_norm/k_norm` [256]); MLP 6144->512; 5 sliding layers -> 4 sliding + 1 full (window 2049);
full rotary -> `partial_rotary_factor 0.25` + MRoPE ([11,11,10], interleaved); `is_causal: true` -> `false`
(`mask_mode: consecutive`); taps `[20,24,28,32,36]` -> `[0,10,20,30,39]` (tap 0 is on *the first* PP stage: a 20/20
split cannot host it without shipping rows over the link); zero-centered gammas on block/hidden/pre_fc/hc norms. = a second
drafter backend (HC mixing + output gate + head_dim 256 + non-causal mask + MRoPE 0.25 + full attention layer), >=1 week.

## 5 Arms (c=1, PP=2, `--mtp-k 6`)

From `bench/w64/kdfix.sh`: `bench/w64/ab.py --conc 1 --reqs 1 --warm 0 --max-tokens 300 --scenarios edit,fresh`, common
`FLASH_PAR=pp FLASH_PP_LAYERS=20,20 FLASH_MAX_SEQS=4 FLASH_BATCH_K1_N=0`; drafter arms add `--mount /data/dflash2:/dflash2:ro
FLASH_DFLASH=1 FLASH_DFLASH_MODEL=/dflash2/model.safetensors FLASH_DFLASH_PP=1 FLASH_DFLASH_PP_NEXT=1`. Metric = the engine's
per-request line (`server/engine_stats.py`) or `docker logs qe-w64-<arm> | grep -a SpecDecoding`: `Mean acceptance length: X`, `Accepted throughput: Y`.

| arm | env | expect |
|---|---|---|
| A0 MTP alone | `FLASH_DFLASH=0` | 3.99 / 279.6 tok/s (kdfix_mtp, first edit request) |
| A1 DFlash2 alone | DFL | 3.99 / 255.3 tok/s (kdfix_dfl): equal accept, 24 tok/s *below* MTP |
| A2 DMTP unseeded | DFL + `FLASH_DMTP=1` | plumbing + T1-prefix layout only, <= A1 (our block never saw T1) |
| A3 DMTP seeded (foreign) | + `--mount /data/dmtp:/dmtp:ro FLASH_DMTP_MODEL=/dmtp/model.safetensors` | < A1 (trained for the DMTP block) |

Gate: `accept(A3) >= accept(A1)` **and** `tok/s(A3) >= tok/s(A0)`. Cost is not the risk: on PP the MTP head is already paid
(`flash_batch.cuh:795`); the seed adds one 256- and one 2048-wide dot per step (~10 us, 0.2 %).

## 6 Stop rule

1. A1 and A2 on two corpora (code `edit`, narrative `fresh`), 2 requests each - 1 day. A2 is the control for the
   *layout* alone (T1 prefix, no residual).
2. If `accept(A2) <= accept(A1) * 0.95` the prefix layout is out of distribution for our block, so A3 cannot be read
   as a mechanism test: stop DMTP on our drafter, record the negative result (it needs a block trained with the prefix).
3. If A2 is within 5 % and A3's accept >= A1's, hold A3 one more day at c=4, then hand the phase-2 estimate to the lead
   for a go/no-go. No phase-2 code without that decision.
4. `FLASH_DMTP=1` never becomes a default: the seed is only valid with the checkpoint it was trained with.