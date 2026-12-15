# DFlash2 batched drafter (C > 1): implementation notes

Flag: **`FLASH_DFLASH_BATCH=1`** (default 0). With the flag off nothing in this document runs: the per-slot rings are
not allocated, the batched step leaves `svt_` to the MTP chain exactly as before, and the single-conversation
`FLASH_DFLASH_PP=2` path is byte-for-byte the old one (the ring kernels now take a device pointer to the ring, which
for that path is the same ring as before: `Dfl::ringd`, a mirror of `Dfl::ring` whose pointers never change).

Code: `src/flash/flash_dfl.cuh` (state, kernels, the per-segment loop), `src/flash/flash_batch.cuh` (the gate, the
graph-key bit, the call). Design: `docs/DFLASH2-PP-BATCHED.md` stages 1-2 **without** the tap-ring/catch-up half of
stage 3; the reviewer's corrections (`docs/REVIEW-DFLASH2-PP.md`) are taken as given, e.g. `bases[]` is a period and
is not used here at all.

## 1. Why the old path could not do C > 1

`dfl_step` was gated on `nseg == 1` because every step of the drafter used **one** ring (`Dfl::ring`) and the slot
switched per step through `dfl_bind`: the live ring goes to that slot's pinned `store`, the next slot's comes back
(2 x 10.8 MB of PCIe traffic per slot switch, plus a host-side protocol (`dfl_tr_step` / `dfl_bind` / `dfl_catchup`)
that cannot live inside a captured graph). At C = 4 the slots alternate every step, so that is per step.

## 2. Per-slot state (item 1 of the task)

```c
struct dfq::DflSlot { Ring ring; int ctx_pos; int cold; int steps; };   // 10.32 MiB each (2 x NL x RING x DNKV x DHD bf16 + RING tags)
```

* `Dfl::sl` – device array of `nslots` of them, allocated **once** in `dfl_load`, addressed by slot number for the life
  of the worker; `Dfl::slh` is the host mirror of the (never re-pointed) ring pointers plus diagnostics.
* `nslots = min(FLASH_DFLASH_BATCH_SLOTS (default 8), kMaxSlots (32), p_.max_seqs or 32)` – **from the environment
  only, never from free VRAM**, because every rank's graphs must have the same shape. Memory: 8 rings = 82.6 MiB on top
  of the existing 0.23 GB. A rank that cannot fit them throws `DflNoMem`, which drops the drafter on *all* ranks
  (`dfl_agree`) instead of leaving the ranks with different graph shapes.
* Ring kernels (`k_attn`, `k_attn_mma`, `k_kv_ctx`, `k_ring_inval`, `k_ring_fill_test`) now take `const Ring*` and
  dereference once. The single path passes `Dfl::ringd`; the batched path passes `Dfl::rings`, a device `Ring` that
  `k_dfl_ring_bind` fills from `sl[slot]` **on the device** (`slot` comes from `bseg_d_`, never from a host value: that
  is exactly the frozen-slot bug of `FLASH_DFLASH_PP=1`).
* No `store`, no `dfl_bind`, no per-step copies. The invariant that replaces them: *before a slot's step, tags at and
  above that step's first position are dropped*. What remains trusted is this slot's own history at positions below the
  step; rows at or above the anchor are invisible anyway (`k_attn`: `p < apos`).

## 3. The batched step (item 2)

In `batch_body`, after `k_accept_b` (and `k_next_b`, so the MTP chain is there for the rows the drafter does not
overwrite): `dfl_batch()` takes the batched branch when `batch_launch` planned the step. Per segment `i`, in row order:

1. `k_dfl_plan` (1 block, `MAXM` threads) writes the step's plan from the step's own device metadata:
   `flp[i] = svp[slot * 2]` (anchor position), `flk[i] = min(rows - 1, min(lim[i], BLK - 1))` (draft clamp).
2. `k_dfl_ring_bind` (1 block) makes `sl[slot]` the step's ring and drops its tags `>= rpos_[i * rows]`.
3. Context pass on the segment's `rows` tap rows: `gemv_w8_rows` (fc) -> `k_rms` -> per layer `gemv_w8_rows` (kv) ->
   `k_kv_ctx(..., pos = rpos_ + i * rows, ring = rings)`. Unchanged kernels; only the ring and the position changed from
   "one per step" to "one per segment".
4. `dfl_block(otok_, bacc_ + i, flp + i, nullptr)` – **the existing 8-row block kernel, unmodified**: the anchor token is
   `otok_[bacc_[i]]` (the segment's emitted token) and the position is the segment's anchor, both device pointers at
   fixed addresses, so a captured step replays them with fresh values.
5. `k_dfl_chain_b` writes the chain for that segment (next point) before the next segment overwrites the shared
   workspace.

Cost: `nseg` sequential 8-row blocks (the doc's stage-1 "ndfl sequential blocks", not 2b): from the step-cost table
~0.2 ms per block, i.e. +0.2 ms per extra segment per step, against ~2-3 extra accepted tokens per step.
The lookup pass does **not** run on a step the drafter owns (as on the C=1 drafter path today: two writers of `svt_`
is stage 3).

## 4. Hand-off and the per-segment clamp (item 3)

`k_dfl_chain_b` writes the same three things as the MTP hand-off `k_next_b`, into the same `svt_` row:

```c
v = svt + slot * (MAXM + 1);   // slot from bseg_d_
v[0]        = otok[bacc[i]];   // the segment's emitted (anchor) token
v[1 + j]    = tok[1 + j];      // draft j, for j < kd
```

So `k_accept_b` (and everything after it) is untouched. The clamp is per segment:
`kd = min(rows - 1, lim)` with `rows` the segment's rows and `lim` its accept limit (`bseg_d_ + MAXM`). Because the gate
refuses `k + 1 > BLK` there is no second clamp: **every draft the plan asks for is written** (`flk == min(rows - 1,
lim)`, the width invariant of docs/DEAD-ENDS.md item 2). Rows past `rows - 1` are never read by the accept path; a step
with `k > 7` (a wide MTP arm) runs on MTP as a whole. The old single-conversation path keeps its own clamp
(`min(m - 1, 7)`) and is not touched.

## 5. The gate and the CHECK (item 4)

`batch_launch` decides the plan **before the graph key**, because the number of block launches inside the captured body
is part of the graph's shape (`key |= bd << 44`; bit 44 was unused). A step is served as a whole or not at all - a mixed
step would need the per-segment plan in the key and a per-segment tap layout in the device metadata, and stage 1 is one
graph shape per (segments, drafts). The whole step falls back to MTP (one rate-limited `[dflbatch-gate]` line names the
limit) when:

| refusal | limit it names |
| --- | --- |
| `nseg > nslots` | per-slot rings: `FLASH_DFLASH_BATCH_SLOTS` (default 8), max `kMaxSlots` 32 |
| some `slot >= nslots` | a slot without a ring |
| `k + 1 > BLK` (8 rows) | the block's width: a wider step would need the chain clamped and half its rows on MTP |
| ragged rows (`rows_i != k + 1`) | uniform `k + 1` rows per segment (the captured tap source is at a fixed stride) |
| `bmask_` (grammar-constrained) | the step's own draft rows are the driver's |
| `k == 0`, `m <= 1`, not the last stage | nothing to draft |

and `dfl_batch` itself carries a hard `CHECK` that names the same limits, so a plan that ever reached the loop with a
shape the path cannot serve stops there instead of writing a wrong chain:

```c
CHECK(nr >= 2 && nr <= MAXP && d.bn_n == nseg && nseg >= 1 && nseg <= d.nslots && nseg * nr <= MAXM,
      "flash batch: DFlash2 batched drafter cannot serve %d segments x %d rows (%d per-slot rings, %d rows per launch)", ...);
```

On a **refused** step the slots' rings are invalidated from the host position mirror (`svpos_[slot]`, the previous
step's anchor): that drops the rows of the drafts the previous step did not get accepted, which would otherwise stay
below the next step's base and be read as if they were real tokens. Conservative by construction (it can only drop
rows).

## 6. What is NOT implemented (and what it costs)

1. **Per-slot tap ring / catch-up** (doc 3.4, stage 3). The batched path never reads `tring`: the tap hook writes the
   step's rows to the staging buffer by **row number** (`k_tap`, no position, no collision between slots). Consequence:
   a step of a slot that is not drafted (refused, or a hole from a step the gate refused) leaves a **hole** in that
   slot's history - positions in `(prev anchor, this base)` are simply missing. Holes weaken the drafts; they cannot make
   them wrong (the target verifies), and `dfl_catchup` is not run for the per-slot rings.
2. **Prompt rows: captured, but at a second context pass per prefill.** `dfl_prefill_end` fills the bound slot's ring
   with the same rows it already builds for the live ring (`d->tap`, the same `rows = min(n, tapcap)`), i.e. one extra
   context pass per prefill with the flag on (the `8-row context pass` number of the bench x rows / 8; the prefill
   already pays the same pass once). `dfl_ext_end` (a prompt handed over by other workers) cannot copy rows (they are
   not on this card): there the slot ring is dropped to cold instead - drafts on generated text only, never wrong rows.
   `dfl_forget` / `dfl_copy` (slot hand-over, archive reload) drop the slot ring as well: it is not copied (10.8 MB per
   slot) and nothing of the old conversation may stay trusted.
3. **Drafter + lookup in one step** (doc stage 3, item 2): the lookup pass stays off on drafter-owned steps.
4. **Ragged rows** (doc stage 3, item 1): refused, MTP for the step.
5. **More than `nslots` concurrent slots**: refused, MTP for the step. `FLASH_DFLASH_BATCH_SLOTS=16` costs
   165 MiB and serves c=16 if the card has room.
6. **Row batching inside the block** (doc 2b): `nseg` sequential blocks. The 25 %-of-`bgpu_last_` rule in doc stage 0
   is the trigger to do it.
7. `sq`-sampling / grammar-constrained steps: refused, as above.

## 7. Verification

Compile (the translation unit that includes both headers is `src/flash/flash.cu`; `QE_Q35` is the build the drafter
exists in, `--expt-relaxed-constexpr` is what CMakeLists adds):

```
ssh homelab 'cd /home/aleksei/Projects/homelab/ai/qengine && /usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_86 --use_fast_math -lineinfo \
  --expt-relaxed-constexpr -DQE_Q35=1 -Isrc -Isrc/flash -c src/flash/flash.cu -o /tmp/dfl_batch.o'
```

Result: nvcc exit 0, **0 errors**, 1m51s. The 33 warnings in the log are the pre-existing ones (host_mem.h `snprintf`
truncation notes, the C++20 lambda-template remark); none names flash_dfl.cuh or flash_batch.cuh. The first attempt
without `--expt-relaxed-constexpr` fails inside flash_kernels.cuh (the ngram constexpr), which is why the project's
CMakeLists sets that flag - not a defect of this change.

### A/B to run (the actual measurement; needs the GPU/docker side, not run here)

Same stand as `bench/w64/dfl_pp2.sh` (PP 20/20, `--mtp-k 6`, greedy, `--max-ctx 840K`), c=1 and c=4, scenarios
`edit` and `fresh`:

```bash
# arm 1: MTP baseline
IMG=qengine:w64-dfl2 BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=20,20 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 \
      --env FLASH_MTP_K=6 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
DFL=(--mount /data/dflash2:/dflash2:ro --env FLASH_DFLASH=1 --env FLASH_DFLASH_MODEL=/dflash2/model.safetensors)
python3 bench/w64/ab.py --name dflb_mtp --image $IMG --corpus /tmp/qe-corpus/dflb_mtp --port 18080 \
  --temperature 0 --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 \
  --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "${BASE[@]}" --env FLASH_DFLASH=0
# arm 2: the C=1 drafter (reference: FLASH_DFLASH_PP=2, the current working path)
python3 bench/w64/ab.py --name dflb_c1 --image $IMG --corpus /tmp/qe-corpus/dflb_c1 --port 18081 \
  --temperature 0 --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 \
  --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "${BASE[@]}" "${DFL[@]}" --env FLASH_DFLASH_PP=2
# arm 3: the batched drafter (C >= 1), the new code - the same stand, the same k, the same prompts
python3 bench/w64/ab.py --name dflb_batch --image $IMG --corpus /tmp/qe-corpus/dflb_batch --port 18082 \
  --temperature 0 --scenarios edit,fresh --conc 1,4 --reqs 2 --max-tokens 400 \
  --args "--max-ctx 840K --mtp-k 6 --metrics-host 0.0.0.0" "${BASE[@]}" "${DFL[@]}" --env FLASH_DFLASH_BATCH=1
python3 bench/w64/summary.py dflb_mtp dflb_c1 dflb_batch
```

`ab.py --keep` keeps the servers for the logs; `FLASH_GRAPH=0` + `FLASH_DFLASH_DEBUG=1` is the readable variant of arm 3
(the drafter's `[dfldbg]` does D2H copies, which a captured step cannot).

Pass criteria (doc stage 1/2): (a) arm 3 at c=1 reproduces arm 2 within noise - same prompts, same k; (b) parity at
c=4: 4/4 answers byte-identical to arm 1 and to four separate c=1 runs on the same prompts (this is the test for
"one slot's drafts landed in another slot"); (c) per-slot acceptance >= 0.9 x that slot's c=1 acceptance, and
|slot0 - slot1| <= 5 pp when the same prompt runs twice with the slots swapped; (d) c=4 tok/s > arm 1 (MTP) c=4, and
`bgpu_last_` grows by less than ~0.5 ms at c=4. Logs to read: `[flash] DFlash2 batched drafter: N per-slot rings`,
`[dflbatch] call ...` (`FLASH_DFLASH_DEBUG=1`, needs `FLASH_GRAPH=0`), `[dflbatch-gate] MTP step ...` (a refusal that
should not appear at c=4 with `FLASH_DFLASH_BATCH_SLOTS>=4`), `SpecDecoding` lines for acceptance.
