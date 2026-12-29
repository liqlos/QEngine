# Qwen4 kernel proposals for QEngine 2.7.1

[Issue #226](https://github.com/bpx03/QEngine/issues/226) covers three independent, default-off changes to [QEngine 6c62e6df](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). Each proposal has its own branch on the [QEngine fork](https://github.com/liqlos/QEngine). Each patch applies to the clean release. All six orders produce the same integrated tree `84ed28a98588` at `8661d61`.

| Proposal | Patch | Commits in review order | Activation |
|---|---|---|---|
| [A · Single-row decode](https://github.com/liqlos/QEngine/tree/perf/qwen4-sm86-step) | [decode.patch](patches/decode.patch) | `f789713` projections and attention → `a9cbf3c` routing and experts | `FLASH_Q35_SM86_DECODE=1` |
| [B · Long context](https://github.com/liqlos/QEngine/tree/perf/qwen4-sm86-context) | [context.patch](patches/context.patch) | `99a9598` prefill kernels → `162a535` workspace and block selection → `4979e81` Linux archive writes | `FLASH_Q35_SM86_CONTEXT=1` |
| [C · Grouped MoE](https://github.com/liqlos/QEngine/tree/perf/qwen4-sm86-grouped) | [grouped.patch](patches/grouped.patch) | `2e59141` gate/up and down with independent controls | `FLASH_MOE_GU_16=1 FLASH_MOE_DN_COMPACT=1` |

The [original 96-turn run](https://github.com/bpx03/QEngine/issues/226) reached 198 decode and 9,083 prefill tok/s on a single RTX 3090. That lab build included changes to memory placement. A and B target this workload. C only runs at 9–16 rows and contributed zero to the one-row result. Compare each candidate with its own interleaved stock and flag-off runs. Adding isolated gains overstates their combined effect.

Use `git apply` on the linked patch in a clean checkout at `6c62e6df`. For all three together, apply A, B and C once each. Leave the smaller controls below out of the build. The [public replay](#reproduce-the-public-timings) covers a 766-token input, a 10,238-token input, a 410,477-token input, simultaneous requests and prefix reuse. The [release checks](#release-validation) include output comparisons and two-card dispatch.

## A · Single-row decode

### perf(qfn): speed up single-row Qwen4 decode on SM86

**What and why** · Related to #226. A single Qwen4 decode row leaves most SMs idle in attention and repeatedly converts the same activations for dense projections. Reuse the packed HC output for DeltaNet, QKV and routing. Give each attention split four blocks of five warps and merge the partial results in their original order. The second commit submits the router first so the GPU can overlap the shared expert with it. Tied scores use the original routing order.

**Type** · Speed

**Model** · `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`

**Flag** · `FLASH_Q35_SM86_DECODE=1`, default off. Requires single-GPU execution with FP8 KV, FP16 recurrent state and eight decode splits. Joined HC runs on one row and one segment in the K=0 batch path. Other kernels can run when a draft-capable engine has one target row.

On RTX 3090, Nsight Compute measured 168 → 64 registers per HC down thread and 9.02 → 7.33 µs for the router. At position 410,479, attention with 512 selected blocks took 31.49 → 10.85 µs including the merge in an isolated CUDA-event probe.

**Tests** · Built Qwen4 and Flash-Next on Linux. Passed 78 CTests, 24 model-free scripts with optional skips and `test_mm_tables.py d3`. Compute Sanitizer passed the HC and router probes. Windows untested.

**Output** · Both flag settings matched stock on 601 K=2 and 128 K=0 CLI tokens and on all 1,536 public K=0 FP32 logit rows. Ten public cases matched all 14,592 IDs per load and all draft counts. I did not compare MTP logits. With the flag on, all 30,885 output IDs, full FP32 vocabulary rows and cache lengths matched stock over the 96 turns in #226.

**Speed** · Medians of three interleaved C API runs per setting without a profiler. One slot at K=0, eight slots at K=1. An independent worker on the other 3090 shared the pinned n-gram table.

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---|
| 1 conversation, K=0 batch decode (tok/s) | 1 × 3090 | 170.1 | 170.0 | 211.1 | 3 of 3 |
| 1 conversation, K=0 scalar decode (tok/s) | 1 × 3090 | 180.2 | 179.6 | 187.1 | 3 of 3 |
| 1 conversation, K=1 scalar decode (tok/s) | 1 × 3090 | 278.4 | 278.6 | 278.6 | 3 of 3 |
| 4 conversations, K=1 total decode (tok/s) | 1 × 3090 | 670.6 | 670.4 | 669.9 | 3 of 3 |
| 8 conversations, K=1 total decode (tok/s) | 1 × 3090 | 915.8 | 914.7 | 916.3 | 3 of 3 |
| Prefill, 10,238 tokens, K=0 (s) | 1 × 3090 | 1.125 | 1.123 | 1.125 | 3 of 3 |

With 766 input tokens, `step_batch([slot])` gained 24.1% in K=0 decode. The scalar `step` path gained 3.8%. The K=1 results show no material decode gain.

In one separate replay of the first 32 turns from #226 (145k starting context, K=0, 9,353 output tokens), decode reached 152.9 → 153.1 → 188.4 tok/s with stock, flag off and flag on. All 40,960 expert groups fit in VRAM.

**Hardware** · GeForce RTX 3090 24 GB, PCIe 3.0 ×4, 300 W, Linux driver 615.71.09, CUDA 13.3.73. QEngine `6c62e6df` → `a9cbf3c`.

The GPU check uses CUDA compute capability 8.6 (SM86). I tested output and speed only on RTX 3090. Both still need validation on other SM86 cards.

**Reproduction** · [Reproduction kit](https://github.com/liqlos/QEngine/tree/bench/qwen4-sm86-271#reproduce-the-public-timings) · [Download ZIP](https://github.com/liqlos/QEngine/archive/refs/heads/bench/qwen4-sm86-271.zip). Includes public coding prompts, C API runner, profiler commands and results. The recorded conversation is private.

**Docs** · `docs/advanced.md` and `src/models/qfn/AGENTS.md`.

## B · Long context

### perf(qfn): reduce Qwen4 prefill and block selection traffic on SM86

**What and why** · Related to #226. Long prompts repeatedly read the same KV tiles and scan large score buffers. The first commit stages paired FP8 tiles, reuses index query fragments and fuses expert quantization. The second bounds the index workspace and selects blocks for both prefill and one-row decode. A sampled cutoff reduces the search space. The selector counts the full row, refines the exact threshold and resolves ties in the original order. It rescans the full row if the candidate count falls outside the supported range. The last commit uses the n-gram pool to prefault large pageable archive writes on Linux. It can be omitted independently when reviewing the CUDA changes.

**Type** · Speed

**Model** · `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`

**Flag** · `FLASH_Q35_SM86_CONTEXT=1`, default off. For single-GPU execution with FP8 KV and up to 524,288 positions. Scratch reuse and page preparation require one slot with drafting disabled at load (`FLASH_MTP_K=0 FLASH_DFLASH=0`, also `--k 0` for the CLI). Page preparation applies only to Linux C API writes of at least 16 MiB. With the default segmented indexer and capacity for 32,769–131,072 blocks, prefill can select in place with that scratch. One-row decode can use the selector independently.

Nsight Compute measured 657 → 134 MB of DRAM reads for a 320-row selector launch at 410k. Reusing scratch also leaves room for more of the original experts on the GPU. All selected experts are evaluated.

**Tests** · Built Qwen4 and Flash-Next on Linux. Passed 78 CTests, 24 model-free scripts with optional skips and `test_mm_tables.py d3`. Checked 230 selector cases and ran Compute Sanitizer on five. Windows untested.

**Output** · Both flag settings matched stock on 601 K=2 and 128 K=0 CLI tokens and on all 1,536 public K=0 FP32 logit rows. Ten public cases matched all 14,592 IDs per load and all draft counts. I did not compare MTP logits. With the flag on, all 30,885 output IDs, full FP32 vocabulary rows and cache lengths matched stock over the 96 turns in #226.

**Speed** · Medians of three interleaved C API runs per setting without a profiler. One slot at K=0, eight slots at K=1. An independent worker on the other 3090 shared the pinned n-gram table.

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---|
| 1 conversation, K=0 batch decode (tok/s) | 1 × 3090 | 170.9 | 170.8 | 171.5 | 3 of 3 |
| 1 conversation, K=0 scalar decode (tok/s) | 1 × 3090 | 181.0 | 181.1 | 181.6 | 3 of 3 |
| 1 conversation, K=1 scalar decode (tok/s) | 1 × 3090 | 280.8 | 281.4 | 281.6 | 3 of 3 |
| 4 conversations, K=1 total decode (tok/s) | 1 × 3090 | 685.3 | 685.1 | 684.9 | 3 of 3 |
| 8 conversations, K=1 total decode (tok/s) | 1 × 3090 | 937.7 | 937.4 | 937.5 | 3 of 3 |
| Prefill, 10,238 tokens, K=0 (s) | 1 × 3090 | 0.986 | 0.985 | 0.870 | 3 of 3 |

On the 10,238-token prompt, prefill throughput improved by 13.4% at K=0. With K=1, prefill took 1.014 → 1.016 → 0.902 s. The one-slot memory changes stay off with K=1.

In one separate replay of the first 32 turns from #226 (145k starting context, K=0, 191,110 uncached input tokens), prefill reached 6,701 → 6,733 → 7,522 tok/s with stock, flag off and flag on. This run used an RTX 3090 on PCIe 3.0 ×4. All 40,960 expert groups fit in VRAM.

**Hardware** · GeForce RTX 3090 24 GB, PCIe 4.0 ×16, 300 W, Linux driver 615.71.09, CUDA 13.3.73. QEngine `6c62e6df` → `4979e81`.

The GPU check uses CUDA compute capability 8.6 (SM86). I tested output and speed only on RTX 3090. Both still need validation on other SM86 cards.

**Reproduction** · [Reproduction kit](https://github.com/liqlos/QEngine/tree/bench/qwen4-sm86-271#reproduce-the-public-timings) · [Download ZIP](https://github.com/liqlos/QEngine/archive/refs/heads/bench/qwen4-sm86-271.zip). Includes public coding prompts, C API runner, profiler commands and results. The recorded conversation is private.

**Docs** · `docs/advanced.md` and `src/models/qfn/AGENTS.md`.

## C · Grouped MoE

### perf(qfn): trim unused Qwen4 MoE tiles at 9–16 decode rows on SM86

**What and why** · Related to #226. Each expert has at most one entry per row. Two eight-row gate/up tiles therefore cover every job at 9–16 rows. The down projection can load the first valid activation for discarded MMA columns. Independent flags let users keep the native down kernel when routes concentrate on a few experts.

**Type** · Speed

**Model** · `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`

**Flags** · Both default to off. Only grouped trunk decode on one GPU qualifies. The compact down path requires multi-warp floating-point accumulation. Prefill, the MTP layer, PP, sharded TP and context parallelism keep their native kernels.

* `FLASH_MOE_GU_16=1` reduced registers per gate/up thread from 157 to 111 in a 16-row Nsight Compute probe.
* `FLASH_MOE_DN_COMPACT=1` reduced L1 global-load sectors from 9.02M to 3.39M in the multi-warp floating-point down kernel. In a separate 16-row timing probe, down took 92.16 → 82.43 µs with a pool of 256 routed experts, but 21.12 → 21.50 µs with only ten.

**Tests** · 78 CTests, 24 model-free scripts with optional skips, `test_mm_tables.py d3`, Qwen4 and Flash-Next builds. Compute Sanitizer passed the 9-row/10-expert and 16-row/256-expert probes. In Nsight Systems the combined build ran no new kernels under two-card PP or sharded TP. Windows untested.

**Output** · Flags off and on matched stock. The deterministic K=2 CLI generated the same 601 IDs on the native path. Ten public cases, including active grouped decode, matched all 14,592 IDs per load, draft counts, prefix lengths and per-step output counts. I did not compare MTP logits.

**Speed** · Medians of three interleaved runs per setting through the C API. Both switches change together. An independent worker on the second 3090 shared the pinned n-gram table. No profiler during timing.

| Point | Cards | Before | After, flags off | After, flags on | Runs |
|---|---|---:|---:|---:|---|
| 1 conversation, K=1 decode (tok/s) | 1 × 3090 | 280.6 | 281.5 | 281.2 | 3 of 3 |
| 4 conversations, K=1 total decode (tok/s) | 1 × 3090 | 685.3 | 684.8 | 684.4 | 3 of 3 |
| 8 conversations, K=1 total decode (tok/s) | 1 × 3090 | 937.3 | 936.6 | 1,002.2 | 3 of 3 |
| 4 conversations, forced K=2 total decode (tok/s) | 1 × 3090 | 632.4 | 631.6 | 668.7 | 3 of 3 |
| Prefill, 10,238 tokens (s) | 1 × 3090 | 1.015 | 1.013 | 1.014 | 3 of 3 |

At K=1, eight sessions produce up to 16 rows and gain 6.9%. Four sessions produce up to eight rows and stay on the original kernels. With `FLASH_BATCH_K1_N=0`, four sessions can reach 12 rows at K=2 and gained 5.7%.

With the default cap and eight sessions, a separate three-run comparison gave 872.8 → 872.8 → 926.6 tok/s on 94,126 input tokens and 893.1 → 893.0 → 948.6 tok/s with 98,256 of 98,549 input tokens cached. Both gained 6.2% in aggregate decode.

**Hardware** · GeForce RTX 3090 24 GB, PCIe 4.0 ×16, 300 W, Linux driver 615.71.09, CUDA 13.3.73. QEngine `6c62e6df` → `2e59141`.

The GPU check uses CUDA compute capability 8.6 (SM86). I tested output and speed only on RTX 3090. Both still need validation on other SM86 cards.

**Reproduction** · [Reproduction kit](https://github.com/liqlos/QEngine/tree/bench/qwen4-sm86-271#reproduce-the-public-timings) · [Download ZIP](https://github.com/liqlos/QEngine/archive/refs/heads/bench/qwen4-sm86-271.zip). Includes public prompts, the C API runner, grouped MoE probe and timing tables.

**Docs** · `docs/advanced.md`.

## Recorded 32-turn window

[Per-load measurements](results/workloads/qwen4/upstream-145k-gpu0.csv) on GPU 0, PCIe 3.0 ×4. This is the 144,999-token window from #226, one load per setting, one slot, K=0, no profiler, no other worker sharing the pinned n-gram table. Each load matched all 9,353 output IDs and cache lengths. Prefill counts 191,110 uncached input tokens through the first output of each turn. Decode counts the remaining 9,321 output tokens. All 40,960 routed groups fit on the card throughout this comparison.

| Setting | Prefill (tok/s) | Decode (tok/s) | Engine time (s) |
|---|---:|---:|---:|
| Stock | 6,701 | 152.9 | 89.46 |
| A | 6,750 | 188.4 | 77.78 |
| B | 7,522 | 153.4 | 86.17 |
| All flags off | 6,736 | 153.1 | 89.25 |
| All flags on | 7,941 | 200.3 | 70.61 |

C is inactive here. The CSV also includes intermediate commits of A and B and the earlier lab build. This single window illustrates the workload behind #226. The repeated comparisons below use public prompts.

## One-slot controls on public prompts

[A on GPU 0](results/workloads/qwen4/upstream-decode-slot.csv) and [B on GPU 1](results/workloads/qwen4/upstream-context-slot.csv) ran independently on the pristine release with each patch applied separately. Each triplet gives the median of three loads per setting, stock → flag off → flag on. The workers shared the pinned INT8 n-gram table and started measurement after both models loaded. Each load matched the same 1,536 output IDs, prompt and cache lengths, and step sizes. No drafts, one slot. These runs exclude logit readback.

| Patch and API | Input tokens | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|
| A · `step_batch` | 766 | 5,715 → 5,692 → 5,716 | 170.1 → 170.0 → 211.1 |
| A · `step_batch` | 10,238 | 9,097 → 9,119 → 9,097 | 161.7 → 161.6 → 201.0 |
| A · `step` | 766 | 5,971 → 6,018 → 5,941 | 180.2 → 179.6 → 187.1 |
| B · `step_batch` | 766 | 8,957 → 8,961 → 9,514 | 170.9 → 170.8 → 171.5 |
| B · `step_batch` | 10,238 | 10,379 → 10,392 → 11,770 | 162.4 → 162.3 → 164.1 |
| B · `step` | 10,238 | 10,226 → 10,241 → 11,502 | 169.1 → 169.0 → 170.7 |

The one-slot B runs used a context capacity of 229,376 tokens or 57,344 index blocks, including on the 10,238-token input. QEngine reported 320 scratch rows and enabled in-place selection. The capacity determines eligibility. The number of scores to scan depends on the current position.

On the 766-token request, A improved batch decode by 24.1% and scalar decode by 3.8%. B raised 10,238-token batch prefill throughput by 13.4%. The two cards have different PCIe links and expert budgets, so compare each patch with its own baseline.

See the ten-case runs for [A](results/workloads/qwen4/upstream-decode-batch.csv) and [B](results/workloads/qwen4/upstream-context-batch.csv) with eight available slots. At K=1, median aggregate decode changed by less than 0.2% for both builds at four and eight active sessions. B raised prefill throughput by 4.8% at four sessions and 4.5% at eight. Every load matched the first reference for output, draft counts, step lengths and cache hits.

## Combined build on short and medium prompts

[GPU 0, PCIe 3.0 ×4](results/workloads/qwen4/upstream-joint-batch.csv). Each triplet is **stock → all flags off → all flags on**, with three interleaved loads per setting. One Qwen4 worker used eight slots, even for a single request. An independent [C comparison on GPU 1](results/workloads/qwen4/upstream-grouped-batch.csv) shared the pinned INT8 n-gram table. Compare each worker with its own stock runs. All output IDs, draft counters, step shapes and cache lengths matched. The decoder reported zero expert misses.

| Path | Input tokens | Prefill (tok/s) | Decode (tok/s) | Decode per session (tok/s) |
|---|---:|---:|---:|---:|
| `step_batch` · 1×K0 | 766 | 7,433.6 → 7,439.4 → 7,724.0 | 170.1 → 170.4 → 211.7 | — |
| `step_batch` · 1×K0 | 10,238 | 9,684.1 → 9,681.5 → 10,940.6 | 161.2 → 161.2 → 203.1 | — |
| `step` · 1×K0 | 766 | 7,473.0 → 7,465.3 → 7,750.4 | 179.7 → 179.7 → 186.6 | — |
| `step` · 1×K0 | 10,238 | 9,683.7 → 9,676.9 → 10,937.2 | 167.9 → 168.0 → 177.8 | — |
| `step` · 1×K1 | 766 | 5,531.2 → 5,442.4 → 5,642.0 | 278.1 → 278.8 → 279.0 | — |
| `step_batch` · 4×K1 | 3,824 | 6,267.4 → 6,199.2 → 6,408.4 | 669.6 → 671.5 → 671.9 | 173.7 → 174.2 → 174.2 |
| `step_batch` · 8×K1 | 9,587 | 7,104.5 → 7,087.7 → 7,380.1 | 915.4 → 913.3 → 976.6 | 117.3 → 117.0 → 125.3 |

The last column gives per-session tok/s as the median of the per-run means. Each session's clock stops at its own completion. The aggregate clock runs through the last session. Both start when the final prompt is admitted. Prefill includes the first token. These are direct engine rates without HTTP or queueing time.

At 766 input tokens the K=0 batch API gains 24.4% in decode and 3.9% in prefill. The scalar API uses only part of A and gains 3.9% in K=0 decode. Scalar K=1 decode changes by 0.3%. The long-history rate in #226 depends on context, KV reuse and expert residency as well as the API path.

### Concurrent requests with the default draft cap

Each load requested K=2. Qwen4 caps it at one draft from four active sessions. At full width the eight-session batch therefore uses 16 rows and qualifies for C. Each triplet is stock → off → on, medians of three interleaved loads. The two workers shared the pinned n-gram table. Each comparison matched 283,392 output IDs including the reference plus per-session draft counts, step sizes and cache lengths.

The long inputs had 94,126 prompt tokens and 12,288 output tokens in total. The separate prefix case had 98,256 cached tokens out of 98,549 and 4,096 output tokens. Admission is the sum of engine time to process all eight prompts, including their first tokens. Direct time to first token is the median across requests measured from simultaneous arrival. Neither includes broker or HTTP overhead.

| Eight sessions | All admissions (ms) | Direct first token (ms) | Total decode (tok/s) | Mean session decode (tok/s) |
|---|---:|---:|---:|---:|
| [C, GPU 1](results/workloads/qwen4/upstream-grouped-native.csv) · long | 9,284.6 → 9,273.7 → 9,292.3 | 4,433.8 → 4,428.0 → 4,437.5 | 872.8 → 872.8 → 926.6 | 112.1 → 112.1 → 119.2 |
| C · cached | 284.9 → 285.4 → 287.8 | 158.0 → 158.3 → 159.8 | 893.1 → 893.0 → 948.6 | 113.3 → 113.3 → 120.4 |
| [Integration, GPU 0](results/workloads/qwen4/upstream-joint-native.csv) · long | 10,399.0 → 10,399.0 → 9,257.7 | 4,987.3 → 5,003.8 → 4,477.6 | 855.3 → 853.7 → 905.7 | 109.8 → 109.6 → 116.4 |
| Integration · cached | 707.9 → 749.7 → 750.2 | 347.5 → 397.9 → 395.6 | 874.8 → 873.0 → 926.9 | 111.0 → 110.7 → 117.6 |

On GPU 1 the long case had 1,140–1,152 decode expert misses per run and the cached case 50–51. On GPU 0 both cases had zero. At four sessions, total decode changed by less than 0.4% for these long and cached cases on either card.

Cached first-token times on GPU 0 fell into two bands, 345–348 and 395–399 ms. Stock, flags off and flags on all had runs in both bands. The three-run median increased by 13.9% with flags on and by 14.5% with flags off. This series alone cannot attribute that difference to a kernel.

### Paired 410k checks

Two complete comparisons per GPU on `public410-1-0` finished before the display GPU became unavailable. Each entry gives both results in run order. Two different single-card workers shared one pinned n-gram table and had `FLASH_PREFIX_GB=0`. The third rotation stopped before either worker returned a result. Keep this partial series separate from three-run medians.

| Patch · GPU · PCIe | Setting | Prefill (tok/s) | Decode (tok/s) | Device groups out of 40,960 | Decode misses |
|---|---|---:|---:|---:|---:|
| [B · 0 · 3.0 ×4](results/workloads/qwen4/upstream-context-paired410.csv) | Stock | 3,851 / 3,849 | 111.8 / 111.6 | 32,256 | 3,261 / 3,261 |
| B | Off | 3,850 / 3,849 | 111.7 / 111.7 | 32,256 | 3,261 / 3,261 |
| B | On | 9,147 / 9,137 | 148.1 / 148.4 | 37,183 | 191 / 191 |
| [Integration · 1 · 4.0 ×16](results/workloads/qwen4/upstream-joint-paired410.csv) | Stock | 7,450 / 7,441 | 131.6 / 131.6 | 30,688 | 4,826 / 4,833 |
| Integration | Off | 7,458 / 7,450 | 131.4 / 131.5 | 30,683 | 4,833 / 4,833 |
| Integration | On | 9,724 / 9,688 | 186.8 / 186.9 | 35,658 | 1,334 / 1,335 |

All 512 output IDs per load matched stock. The device budget comes from QEngine's initial expert placement log. The CSV field `resident` counts the cold groups in the cache at measurement time. At this length, keeping more groups on the device can change the cost of reading weights across PCIe. Both the patch and the available VRAM differ between the cards, so the two comparisons cannot isolate a PCIe effect.

## Release validation

The [18 Compute Sanitizer summaries](results/microbench/qwen4-sanitizer.csv) cover the standalone probes below, including both choices of the HC residual source. All checks completed without errors or reported hazards. The A probes used `de316cc`. The only later edit to A removed an unused local in the attention kernel. The release libraries before and after that edit matched byte for byte in all 1,258 SM86 code sections and 1,502 constant sections. The B and C probes used the exact candidate revisions.

Each proposal and the integration [passed 78 CTests and ran 24 model-free scripts](results/workloads/qwen4/upstream-checks.csv) from QEngine's CPU test lane on Linux. The scripts exit successfully with optional skips, including missing model assets, PEFT and private conversion tools. Qwen4 and Flash-Next libraries and runners built for SM86. Windows remains untested.

The integration initially failed the two Mistral5 1- and 2-card layout tests while a large replay ran on the same host. Their archive kept two entries even at the test's 128 GiB nominal limit. It also [checks actual host headroom](https://github.com/bpx03/QEngine/blob/6c62e6df/src/models/mistral5/capi_archive.h#L250-L252). The executables matched the passing PR binaries byte for byte. Without the long replay all 78 tests passed on the unchanged build.

With `FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 FLASH_DFLASH=0`, [the K=2 runner](results/workloads/qwen4/upstream-final-cli.csv) returned identical generated lines across stock and all four builds with flags off and on. The final step emitted 601 IDs for a 600-token request. The [K=0 scalar runner](results/workloads/qwen4/upstream-final-scalar-cli.csv) also matched all 128 IDs on the 10,238-token prompt for A, B and the integration. Check the batched path separately, since the CLI cannot exercise C.

[HTTP archive check](results/workloads/qwen4/upstream-http.csv) on GPU 0. The unmodified QEngine server loaded stock, A, B and the integration, each patched library with its flags off and on. Each process served a 23,036-token request, a different request and the original again through `/v1/chat/completions`. All seven processes restored 23,035 tokens from the archive on the third request. All response messages, finish reasons and cache lengths matched stock.

To repeat, use `--max-ctx 229376 --mtp-k 0 --vision 0 --think 0`, the deterministic settings above and `FLASH_MAX_SEQS=1 FLASH_K0_SINGLE=0 FLASH_BATCH_LOOKUP=0 FLASH_KV_POOL_TOKENS=229376 FLASH_KV_ARCHIVE_GB=6 FLASH_ARCHIVE_PINNED=0 FLASH_ARCHIVE_CHECK=1 FLASH_SLOT_LOG=1`. This forces pageable archive writes for B. Send each string as a fresh user message with temperature 0, seed 1234 and a 32-token limit.

```python
table = "The table maps row IDs to values.\n" + "".join(f"{i:04d} = {7*i}\n" for i in range(2048))
question = table + "Return the value for row 1200. Write only its decimal digits."
requests = [question, "Return only the word blue.", question]
```

On the [private 96-turn replay](results/workloads/qwen4/upstream-96-logits.csv), stock, A, B and the integration each matched 30,885 output IDs and the recorded cache lengths. Each also matched a separate stock SHA-256 digest for every row of 248,320 FP32 logits returned by `qe_debug_logits`. This covers greedy K=0 on a single slot. Ignore timings in that file because every row was copied to the host.

Each worker used one 3090 and a 6 GB archive. For simultaneous replays the workers shared the pinned INT8 n-gram table and used `FLASH_PREFIX_GB=0` to disable the separate system-prefix reserve. Two concurrent 410k replays had caused archive pressure on the 64 GB host. Pairing 410k with 145k, then reversing the cards, and pairing 259k with 259k removed the pressure warnings in all twelve loads.

The [single-card trace](results/nsys/qwen4-upstream-review-solo.csv) covered the same eight shapes on GPU 1. The integration with all switches off matched the stock launch counts and shapes for all 182,475 launches. With switches on, A launched the attention tile kernel 930 times and its merge kernel 930 times. Its joined HC path ran only in the single-row batch case. B launched its paired FP8 attention kernel 160 times on the long prompt. Each C kernel ran 640 times at 8×K1 and 520 times at 4×K2. At 4×K1 it never ran. At 8×K2 the full batch has 24 rows, leaving only 80 launches per kernel as requests finished. All output hashes matched stock. The short traces use eight slots and do not exercise B's single-slot scratch reuse.

With all four switches set, Nsight Systems showed no candidate kernel launches during two-card [pipeline parallel](results/nsys/qwen4-upstream-review-pp.csv) or [tensor parallel](results/nsys/qwen4-upstream-review-tp.csv) inference. For each mode, the integration matched stock output on eight 32-token cases. The traces covered both GPUs, with CUDA graph nodes enabled. Kernel launch counts by grid and block shape also matched on both cards in each case.

| Mode | Layers or ranks | Total launches per build | Native grouped gate/up | Native grouped down |
|---|---|---:|---:|---:|
| PP | GPU 0 layers 0–20, GPU 1 layers 21–39 | 181,600 | 1,763 | 1,763 |
| TP | Two ranks, context parallelism off | 453,728 | 3,526 | 3,526 |

The cases were `batch-1-0 solo-1-0 long-1-0 solo-1-1 batch-4-1 batch-8-1 batch-4-2 batch-8-2`, with `FLASH_BATCH_K1_N=0`. For PP, `FLASH_PAR=pp FLASH_PPB_GROUPS=1 FLASH_PPB_PERSIST=1` kept the batch together. For TP we used `FLASH_PAR=tp FLASH_CP=0`. Each output appears on both device rows of the CSV. Count it once. These are dispatch checks, with no claim of multi-GPU speedup.

The upstream [D3 worker check](results/workloads/qwen4/upstream-d3.csv) passed all nine assertions on stock, each candidate and the integration. Run `DEVICES=0,1 python3 tests/test_mm_tables.py "$MODEL" d3` with `QE_LIB` pointing to the build and the candidate flags set. Leave `FLASH_PAR` unset. During a 9,016-token context-parallel prefill, the other worker made four decode steps. All five IDs for the synthetic image chat matched its solo run, and the long text logits matched the isolated prompt.

## Reproduce the public timings

The [runner](replay/upstream.py) creates `public410` by inserting the interiors of eight [public code prompts](replay/p0_fixture.py) into `t2_idx`. It keeps one chat wrapper, repeats the excerpts to reach 410,477 input tokens and requests 512 greedy outputs with EOS ignored. Its pool has 475,136 tokens. The length matches the longest first prompt in #226. The original conversation and its cached continuations remain private. SHA-256 over little-endian uint32 input IDs is `6babcf1918d620a8792074a0f2927b713ef2c48c6de790089ad4838df7a29732`.

Use a clean and patched build as [below](#reproduce-the-grouped-comparison). From the replay root, set `QE` to the clean checkout, `MODEL` to the local checkpoint and `BASE` and `PATCHED` to absolute paths of the respective `libqflash_q35.so` files. Start in a clean shell with a single visible card. The loop runs B by default. For A set `flags=(FLASH_Q35_SM86_DECODE)`. For C set `flags=(FLASH_MOE_GU_16 FLASH_MOE_DN_COMPACT)`.

```bash
set -euo pipefail
export MODEL PYTHONPATH="$QE/server" FLASH_PAR=tp FLASH_K0_SINGLE=0
python3 replay/p0_fixture.py verify
out=$(mktemp -d)
flags=(FLASH_Q35_SM86_CONTEXT)
# For the integration use the combined library and add the other flags.
# flags+=(FLASH_Q35_SM86_DECODE FLASH_MOE_GU_16 FLASH_MOE_DN_COMPACT)
cases=(public410-1-0)
opts=(--one-slot)
if [[ ${cases[0]} == public410-1-0 ]]; then export FLASH_PREFIX_GB=0; fi
files=()
for run in 1-base 1-off 1-on 2-on 2-base 2-off 3-off 3-on 3-base; do
    lib=$PATCHED
    if [[ $run == *-base ]]; then lib=$BASE; fi
    enabled=0
    if [[ $run == *-on ]]; then enabled=1; fi
    files+=("$out/$run.jsonl")
    env QE_LIB="$lib" "${flags[@]/%/=$enabled}" python3 replay/upstream.py run "${opts[@]}" \
        "$out/$run.jsonl" "${cases[@]}" > "$out/$run.log" 2>&1
    grep -Fq 'verify head: INT4 screen' "$out/$run.log"
done
python3 replay/upstream.py report "${files[@]}"
```

For each other series replace `opts` and `cases` together before the loop and use a fresh output directory. Keep the order, since a first request can include graph capture. The numeric suffixes denote session count and requested K.

| Series | Options | Cases in order |
|---|---|---|
| K=0, one slot | `opts=(--one-slot)` | `cases=(batch-1-0 batchlong-1-0 solo-1-0 long-1-0)` |
| Eight slots, explicit draft counts | `opts=()` | `cases=(solo-1-1 batch-4-1 batch-8-1 long-1-1 batch-4-2 batch-8-2 solo-1-0 long-1-0 batch-1-0 batchlong-1-0)` |
| Eight slots, Qwen4's default cap | `opts=(--native-cap)` | `cases=(solo-1-2 batch-4-2 batch-8-2 long-1-2 batchlong-8-2 prefix-8-2 batchlong-4-2 prefix-4-2)` |

The default cap limits K to one from four active sessions on Qwen4. At full width, four such sessions have eight target and draft rows together. Eight sessions have sixteen. Only the latter can exercise C. An explicit K=2 run disables this cap. Check the actual dispatch in the profiles.

### Output and boundary checks

Add `--audit-logits` to the one-slot, four-case series for a separate correctness run. On [GPU 0](results/workloads/qwen4/upstream-decode-logits-final.csv) A and the integration matched all 1,536 stock FP32 rows with flags off and on. On [GPU 1](results/workloads/qwen4/upstream-context-logits-final.csv) B and the integration passed the same check. For the boundary cases below, repeat with `FLASH_GRAPH=0` and `FLASH_GRAPH=1` exported. One pass per build suffices for output checks.

```bash
opts=(--one-slot --audit-logits)
cases=(cut{2047,2048,2049,2051,2052,2367,2368,2369,2370,2399,2400,2401,2402,2559,2560,2561,2562,2592,2593,2687,2688,2689,2690,4095,4096,4097,8191,8192,8193}-1-0)
```

All 29 cases matched for stock, B and the integration under [eager execution](results/workloads/qwen4/upstream-cuts-eager.csv) and [CUDA Graphs](results/workloads/qwen4/upstream-cuts-graph.csv). Output and logit digests also matched across modes. These cuts exercise the transition at 512 selected blocks and prefill tails around 320- and 512-row boundaries. On the first six private turns [A](results/workloads/qwen4/upstream-review-logits-l.csv), [B](results/workloads/qwen4/upstream-review-logits-r.csv) and their integration matched all 1,572 full FP32 vocabulary rows. Ignore timings with logit readback.

### Check the single-row and selection kernels

In the [A routing probe](results/ncu/qwen4-upstream-review-decode.csv), the native and packed router kernels took 9.024 and 7.328 µs. The [final B selector](results/ncu/qwen4-upstream-review-context.csv) reduced DRAM reads from 656.9 to 133.7 MB for 320 rows at 410k. These are medians of three captures per case on one RTX 3090. The [launch order probe](results/microbench/qwen4-route-graph.csv) shows a separate effect. With the final router it took 6.35 µs per warm pair when the shared projection was submitted first and 6.16 µs with the router first. The larger order-only delta in the earlier control used a slower router.

Use `QE` for a QEngine checkout with A and B applied and a CMake build at `$QE/build`. For individual proposals, build [joined HC](bench/qwen4_joined_bench.cu) and [routing](bench/qwen4_route_bench.cu) with A, and the [selector](bench/qwen4_index_bench.cu) with B. Compile on Linux with CUDA 13.3 for the same target as the model. Run from the replay root.

```bash
set -euo pipefail
mkdir -p build
for probe in joined route index; do
    nvcc -arch=sm_86 -std=c++20 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
        -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -I"$QE/src" -I"$QE/build/gen" -lineinfo -Xptxas=-v \
        "bench/qwen4_${probe}_bench.cu" -o "build/$probe"
done
build/joined --iters 24
build/joined --iters 24 --no-y
build/route --iters 500
build/route --pair --iters 80
build/index
for tool in memcheck synccheck racecheck; do
    for probe in route index; do
        compute-sanitizer --tool "$tool" --error-exitcode 9 "build/$probe" --sanity
    done
    for state in pending fresh; do
        extra=()
        if [[ $state == fresh ]]; then extra=(--no-y); fi
        compute-sanitizer --tool "$tool" --error-exitcode 9 build/joined "${extra[@]}" \
            --layers 2 --iters 1 --profile joined
    done
done
```

Use separate Nsight Compute runs for the counters. One row in the selector probe uses the segmented and grid variants. The 320-row comparison uses stock and sample. The CUDA graph in `route --pair` measures two launch orders outside the profiler. CUDA schedules independent graph nodes, so the actual overlap can vary.

```bash
metrics=$(head -1 results/ncu/qwen4-upstream-overlap.csv | cut -d, -f5-)
out=$(mktemp -d)
for rep in 1 2 3; do
    for item in joined:stock joined:joined joined:fresh route:stock route:merged route:packed \
                index:segmented index:grid index:stock index:sample; do
        probe=${item%:*}
        mode=${item#*:}
        args=(--profile "$mode")
        if [[ $mode == fresh ]]; then args=(--profile joined --no-y); fi
        ncu --profile-from-start off --kernel-name-base demangled --cache-control none --clock-control none \
            --print-units base --metrics "$metrics" --page raw --csv --log-file "$out/$probe-$mode-$rep.csv" \
            "build/$probe" "${args[@]}"
    done
done
```

## Timings under host contention

During an [early C run](results/workloads/qwen4/upstream-grouped.csv) the other GPU ran [shorter controls](results/workloads/qwen4/upstream-screen2.csv) and CPU builds were active. The workers waited for each other at both ends of each load. All 129,024 C-series IDs including references matched, as did draft counts and step shapes. At 8×K1, median full-step time improved from 15.96 to 15.03 ms while aggregate decode fell from 923.8 to 904.7 tok/s. The inactive 10K K=0 control also fell from 166.6 to 146.0 tok/s. This series is retained in full. Step latency alone cannot establish a throughput gain.

## Early attention-only controls

The following A and B results isolate [single-row attention](patches/attention.patch) at `ce6c8db` and [raw FP8 staging](patches/prefill.patch) at `4d589ca`. They predate the full proposals. Apply each control by itself to the clean release.

### Public MTP controls

The [deterministic check](results/workloads/qwen4/upstream-cli.csv) includes the CLI binary hash and build ID for each candidate. Each 600-token request finished on a K=2 step with 601 IDs. The CLI control alone cannot establish that a batched kernel was reached.

For each table I ran three rotations of stock/off/on, on/stock/off and off/on/stock. Each result is the median of three fresh processes on the same GPU. Decode is aggregate tok/s after the first token of each session. Prefill time includes the first token. The [A control](results/workloads/qwen4/upstream-qsa-mtp.csv) and [B control](results/workloads/qwen4/upstream-prefill-mtp.csv) comparisons each cover 63 cases with 73,728 generated IDs including references. Each case matched stock on inputs, output IDs, prefix lengths, accepted and proposed drafts, and step sizes. These runs did not read logits.

Two independent Qwen4 workers shared the pinned INT8 n-gram table. They waited for each other after loading the model and before closing it. GPU 1 (A, PCIe 4.0 ×16) held 37,569 routed groups on the device. GPU 0 (B, PCIe 3.0 ×4) held 39,208. No decode misses were recorded. Compare within each card. The three B prefill times with the flag disabled were 1.136, 1.192 and 1.193 s. In the last two runs the 766-token solo K=0 input also took 126 and 132 ms instead of 103 ms. All runs are included.

Use the grouped reproduction loop below with the corresponding library and switch. The exact case order for both A and B was `solo-1-1 batch-4-1 batch-8-1 long-1-1 batch-1-1 solo-1-0 long-1-0`. These comparisons use eight slots even in a single conversation. The one-slot replay uses a different memory budget.

### Attention probes

Build [qsa](bench/qwen4_qsa_bench.cu) with the attention-only control and [rowp](bench/qwen4_rowp_bench.cu) with the raw FP8 control in separate trees. Set `QE` to the source root with its CMake build under `build`. Run from the replay root. For B use `probe=rowp`, `arm=raw`, `point=7` and `check=5`.

```bash
probe=qsa arm=cohort point=4 check=4
mkdir -p build
nvcc -arch=sm_86 -std=c++20 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
  -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -I"$QE/src" -I"$QE/build/gen" -lineinfo -Xptxas=-v \
  "bench/qwen4_${probe}_bench.cu" -o "build/$probe"
"build/$probe"
for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 9 "build/$probe" --profile "$arm" "$check"
done
metrics=$(head -1 results/ncu/qwen4-upstream-single.csv | cut -d, -f5-)
for i in 1 2 3; do
    for mode in stock "$arm"; do
        ncu --profile-from-start off --kernel-name-base demangled --cache-control none --clock-control none \
            --metrics "$metrics" --page raw --csv --log-file "build/$probe-$mode-$i.csv" \
            "build/$probe" --profile "$mode" "$point"
    done
done
```

Both probes use six stock/candidate/candidate/stock rounds and report the upper median of 12 unprofiled samples per arm. A graph repeats 32 tile and merge pairs for A, or 16 paired-row launches for B. The NCU table keeps all three runs per arm and each kernel separately. Duration is in ns. Compute Sanitizer reported zero errors on the selected shapes.

* [A](results/microbench/qwen4-qsa.csv) matched BF16 outputs and split maxima for six positions. Four more graph replays varied the position and base offset and checked the native batched merge and combine path.
* [B](results/microbench/qwen4-rowp.csv) matched FP32 partials for eight shapes with 1–512 rows. Its BF16 check uses the same single-split test combine on both sides. Model replay checks the full prefill path, including the production combine.

### Reproduce the one-slot comparison

The first [A](results/workloads/qwen4/upstream-qsa.csv) and [B](results/workloads/qwen4/upstream-prefill.csv) rotations checked 27,648 generated IDs including references. Input identities, output IDs, step sizes and prefix lengths agreed in all 72 cases. Each comparison stayed on its own RTX 3090. GPU 1 held 39,195 expert groups on device for A and GPU 0 held 40,895 for B. Both workers used the same pinned INT8 n-gram table through QEngine's replica API. There were no decode misses. The `resident` field counts cached cold groups, not the full device budget.

These first timings include interference from model loading on the other GPU. For example, stock `long-1-0` for B returned 80.9, 165.6 and 160.1 tok/s. In the A batch-one runs the median step changed from 5.900 to 5.898 to 5.675 ms (stock, off, on). The throughput ratio between the slowest stock run and the fastest candidate would overstate the effect.

Separate [A](results/workloads/qwen4/upstream-qsa-logits.csv) and [B](results/workloads/qwen4/upstream-prefill-logits.csv) audits compared every FP32 vocabulary row returned by `qe_debug_logits`, including the first. All 1,536 row hashes per arm matched stock for both flag states on both branches. Ignore the timing columns of the audit files.

Use the build and environment below with `BASE` and `PATCHED` pointing to the stock and candidate Qwen4 libraries. Start with `FLAG=FLASH_QSA_SM86_COHORT` for A. For B set `FLAG=FLASH_QSA_RAW_KV` and use a fresh output directory. Both use the same 766- and 10,238-token public inputs. The first two cases use the 96-turn replay's `step_batch([slot])` call. The last two use `step`. The public inputs test a different history from the private replay. Use a fresh process per arm. Measure speed without the logit reader.

```bash
set -euo pipefail
mkdir -p build
cases=(batch-1-0 batchlong-1-0 solo-1-0 long-1-0)
for mode in timing audit; do
    opts=(--one-slot)
    if [[ $mode == audit ]]; then opts+=(--audit-logits); fi
    files=()
    for arm in base off on; do
        lib=$PATCHED
        if [[ $arm == base ]]; then lib=$BASE; fi
        enabled=0
        if [[ $arm == on ]]; then enabled=1; fi
        run="build/$FLAG-$mode-$arm"
        env QE_LIB="$lib" "$FLAG=$enabled" python3 replay/upstream.py run "${opts[@]}" \
            "$run.jsonl" "${cases[@]}" > "$run.log" 2>&1
        grep -Fq 'verify head: INT4 screen' "$run.log"
        grep -Fq 'n-gram table INT8 pinned' "$run.log"
        files+=("$run.jsonl")
    done
    python3 replay/upstream.py report "${files[@]}"
done
```

## Isolation evidence for C

[Three seven-arm rotations](results/workloads/qwen4/upstream-pair.csv) on one RTX 3090. Each column is the median of three fresh loads. Decode is aggregate tok/s after the first token per session. The last row is prefill time. The columns for the gate-only tree use `c339bbe`. Both switches in the joint tree use `e3a4ad0`. The later `cefd11d` revision also excludes CP workers linked after load and updates the settings table.

| Sessions × drafts | Stock | Gate tree off | Joint off | Down only | Gate tree on | Gate only | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × K1 | 279.5 | 279.0 | 280.2 | 280.1 | 280.1 | 279.4 | 279.7 |
| 4 × K1 | 674.6 | 679.6 | 677.6 | 677.1 | 673.3 | 676.7 | 675.9 |
| 8 × K1 | 930.1 | 934.5 | 930.4 | 946.9 | 979.8 | 981.0 | 997.5 |
| 4 × K2 | 627.6 | 629.7 | 629.4 | 637.8 | 655.5 | 655.6 | 665.9 |
| 8 × K2 | 922.5 | 923.5 | 924.3 | 923.9 | 924.1 | 920.5 | 923.2 |
| 10,238-token prefill (s) | 1.015 | 1.018 | 1.017 | 1.014 | 1.018 | 1.020 | 1.021 |

At 8×K1 the combined median improved 7.2% over stock. With gate/up already enabled, compact down moved the joint tree from 981.0 to 997.5 tok/s. The three combined runs were 997.5, 932.7 and 998.9 tok/s. In the slow middle run, median full-step time stayed near 14.9 ms. Other work ran on this host, including a separate model on the other GPU. No run has been dropped. All 189 cases matched the reference for inputs, output IDs, prefix lengths, draft counts and step sizes (301,056 output tokens). MTP logits were not compared. All 21 loads used the pinned INT8 n-gram table and the INT4 head with BF16 rescoring. All reported decode misses were zero.

The gate-only and down-only controls below were built independently. Apply [gate.patch](patches/gate.patch) or [down.patch](patches/down.patch) to the pristine release. To reproduce the joint control, apply gate.patch and then [down-after-gate.patch](patches/down-after-gate.patch). Do not apply these on top of grouped.patch. Compare within each series. The upstream build can emit different device code between separate compilations of the same source.

### Gate/up in isolation

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=1 | 1×3090 | 279.2 | 276.2 | 278.9 | 3 each |
| 4 conversations, K=1 | 1×3090 | 677.3 | 674.8 | 678.1 | 3 each |
| 8 conversations, K=1 | 1×3090 | 927.4 | 925.9 | 980.2 | 3 each |
| 4 conversations, K=2 | 1×3090 | 627.0 | 626.4 | 656.1 | 3 each |
| 8 conversations, K=2 | 1×3090 | 922.0 | 920.1 | 923.1 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.016 | 1.015 | 3 each |

In a synthetic 16-row probe with a pool of 256 experts, eight Nsight Compute samples per build showed 24.3% → 32.4% achieved occupancy and 72.8% → 88.6% of peak DRAM throughput. DRAM reads stayed near 113 MB per launch. Mean kernel duration fell from 174.5 to 140.3 µs. Lower register pressure leaves room for more resident warps to cover load latency. Unprofiled CUDA events gave 171.52 → 140.45 µs.

### Down in isolation

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=1 | 1×3090 | 279.2 | 279.5 | 279.3 | 3 each |
| 4 conversations, K=1 | 1×3090 | 677.3 | 675.4 | 678.0 | 3 each |
| 8 conversations, K=1 | 1×3090 | 927.4 | 927.0 | 947.3 | 3 each |
| 4 conversations, K=2 | 1×3090 | 627.0 | 624.6 | 638.0 | 3 each |
| 8 conversations, K=2 | 1×3090 | 922.0 | 921.4 | 922.6 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.013 | 1.016 | 3 each |

In a synthetic 16-row probe with a pool of 256 experts, eight Nsight Compute samples per build showed 9.02M → 3.39M global-load sectors at L1, 4.05M → 2.24M read sectors at L2 and 57.15 → 56.44 MB read from DRAM. Fewer cache transactions help even though weight traffic changes little. Mean kernel duration fell from 90.1 to 82.2 µs.

The original gate/up and down branches both passed 78 CPU tests and 24 model-free Python scripts. The Qwen4 and Flash-Next CLIs and libraries built. Flash-Next was compile-tested only. The deterministic K=2 CLI matched 601 stock IDs with the flags off and on. It exercises the inactive path. The active-path checks below use batched calls.

## Reproduce the grouped comparison

The [isolated results](results/workloads/qwen4/upstream-moe.csv) contain 15 model loads in two allocations on the same card. Stock was shared between the two independent comparisons. Each load ran nine cases and generated 14,336 tokens. Per patch, the three rotations were stock/off/on, on/stock/off and off/on/stock. The first nine rows are the reference. Blank logit checks mean MTP logit rows were unavailable or not requested. All 126 subsequent cases matched the reference for the other checks.

Use the same n-gram placement in every arm. The accepted rotations (`moe1`, `moe2`, `moe4`) all pinned the 20.8 GB INT8 table. The original third rotation switched to the page cache for gate/up on and stock, with 29.6 and 30.7 GB available at the pinning check. Gate/up then produced just 496.4 tok/s at 8×K1. We repeated **all five** loads in that rotation, in the same order. The runner records the native host-memory decision and rejects mixed comparisons. The engine's memory limits stayed unchanged.

Each sampled cold group was resident and decode misses were zero. The count classified as cold varied from 3,099 to 3,123 of 40,960 groups. Other CPU work ran on this host. Interpret small changes in inactive cases with the per-run spread in the CSV.

Use one GeForce RTX 3090, Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 from bpx03 and native QEngine. The measurements here use driver 615.71.09 and CUDA 13.3.73 on Linux. Build each revision with the same compiler and settings. Check `build/qe_build.txt` against the expected commit. For source archives set `QE_GIT_HASH` at configure time. The Qwen4 CLI does not print the Flash-Next `[box]` line.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target flash_run_q35 qflash_q35
```

For the [contributor check](https://github.com/bpx03/QEngine/blob/6c62e6df/CONTRIBUTING.md#3-same-output-before-and-after-engine-changes) generate the exact 766-token input once from the public fixture. Run these commands in **Bash** at the root of the replay files, with `MODEL` set to the checkpoint directory, `BASE` and `GATE` set to the respective `libqflash_q35.so` files, and `PYTHONPATH` pointing to the unmodified QEngine `server` directory. Use a clean environment, one visible device and an empty output directory.

```bash
set -euo pipefail
mkdir -p build
python3 replay/p0_fixture.py verify
PYTHONPATH=replay python3 -c 'from p0_fixture import load_fixture; print(*load_fixture()[1]["short"]["t0_replay"], sep=",")' > build/t0.ids
for arm in base off on; do
    lib=$GATE
    if [[ $arm == base ]]; then lib=$BASE; fi
    enabled=0
    if [[ $arm == on ]]; then enabled=1; fi
    FLASH_MOE_GU_16=$enabled FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 FLASH_DFLASH=0 \
        "$(dirname "$lib")"/flash_run_q35 --model "$MODEL" --dev 0 --ids @build/t0.ids \
        --gen 600 --k 2 --ctx 32768 > "build/$arm.log" 2>&1
    grep -Fq 'verify head: INT4 screen' "build/$arm.log"
    grep '^generated' "build/$arm.log" > "build/$arm.ids"
    cmp build/base.ids "build/$arm.ids"
done
```

The complete generated line including final-step overshoot has 601 IDs. The native CLI is a negative control here. For grouped decode use a fresh process per load. This is the three-arm order for gate/up with the other patch's independent loads omitted. To test down alone replace `GATE` and `FLASH_MOE_GU_16` with `DOWN` and `FLASH_MOE_DN_COMPACT` and use fresh paths.

```bash
cases=(solo-1-1 batch-4-1 batch-8-1 long-1-1 batch-4-2 batch-8-2 solo-1-0 long-1-0 batch-1-1)
files=()
for run in 1-base 1-off 1-on 2-on 2-base 2-off 3-off 3-on 3-base; do
    lib=$GATE
    if [[ $run == *-base ]]; then lib=$BASE; fi
    enabled=0
    if [[ $run == *-on ]]; then enabled=1; fi
    files+=("build/$run.jsonl")
    QE_LIB="$lib" FLASH_MOE_GU_16=$enabled python3 replay/upstream.py run "build/$run.jsonl" "${cases[@]}" > "build/$run.log" 2>&1
    grep -Fq 'verify head: INT4 screen' "build/$run.log"
    grep -Fq 'n-gram table INT8 pinned' "build/$run.log"
done
python3 replay/upstream.py report "${files[@]}"
```

[The runner](replay/upstream.py) reuses the fixed public coding fixture and native server calls. Each case names the API path, session count and requested MTP K. Solo and long use `step`. Batch uses `step_batch`, even for a single conversation. The 10,238-token input is `t2_idx`. Prefixes reset between cases. The 229,376-token pool, eight slots, 6 GB host archive, 96 MB graph allowance and sampling stay fixed. Lookup and DFlash are disabled. The batch K=1 cap is disabled so K=2 can be tested explicitly.

Prefill counts uncached input over the sum of serial admission times through first token. Direct TTFT is the median request latency from simultaneous arrival, including time behind other admissions. Decode counts output after the first token of each session over the shared generation interval. No broker queue or HTTP latency enters these rates. The comparison checks prompt identity, output ID hashes, prefix lengths, accepted and proposed drafts, and each step's active sessions and token count. Use `run --audit-logits` separately on solo K=0 cases. The debug API returns the last head row only.

## Device code check

In the [runtime controls](results/workloads/qwen4/upstream-fallback.csv), KV4 kept both A and B off in the integration. FP32 recurrent state and four attention splits each kept A off. All 2,304 K=0 output IDs and full FP32 rows matched stock. With C requested and `FLASH_MOE_DN_FX=1`, all 4,096 IDs at 8×K1 matched, including the step shapes and draft counts. The fixed-point down path leaves the gate/up choice independent. These runs changed runtime settings on RTX 3090, using the same weight format throughout.

The [SM86 code section comparison](results/microbench/qwen4-sm86-sections.csv) checks 1,240 original executable sections and 1,482 constant sections against each candidate. Normalize compiler-generated IDs and the native template names, then compare the bytes in each cubin. A, B and the integration match 1,239 of the original code sections, and C matches 1,238. The differences are in untouched DeltaNet variants. The native router code in A matches, with an eight-byte increase in its parameter block for the additional pointer. For the index preparation in A, the previous run-time choice increased the native kernel from 10,752 to 14,080 bytes. The compile-time split restores its original bytes. These checks complement flag-off measurements.

### Earlier single-flag controls

Compare the SM86 cubins in the exact Qwen4 libraries used for speed testing. Both patches retained all 1,240 baseline code sections (36,366,720 bytes) and 1,482 constant sections (804,154 bytes). Each added one kernel and its constant section. The following command uses [compare_cubin.py](tools/hardware/compare_cubin.py) with CUDA's `cuobjdump` and GNU `readelf` on PATH. It normalizes only compiler-generated anonymous namespace tags and the two new default template arguments **in symbol names**. Section contents are compared without modification. This does not check host dispatch code.

```bash
export BASE GATE DOWN
PYTHONPATH=tools/hardware python3 - <<'PY'
from pathlib import Path
import os, re
from compare_cubin import sections

def read(path):
    out = {}
    for (unit, name), data in sections(Path(path)).items():
        name = re.sub(r'_GLOBAL__N__[0-9a-f]{8}_', '_GLOBAL__N__HASH_', name)
        name = re.sub(r'(k_moe_gu_gILi\d+E)Li4E', r'\1', name)
        name = re.sub(r'(k_moe_dn_gILb[01]ELi\d+E)Lb0E', r'\1', name)
        assert (unit, name) not in out
        out[unit, name] = data
    return out

base = read(os.environ["BASE"])
for key in ("GATE", "DOWN"):
    candidate = read(os.environ[key])
    assert all(candidate.get(k) == v for k, v in base.items())
    for prefix in (".text.", ".nv.constant"):
        names = [n for _, n in base if n.startswith(prefix)]
        added = [n for _, n in candidate.keys() - base.keys() if n.startswith(prefix)]
        assert len(added) == 1
        print(key, len(names), "matched", added[0])
PY
```

## Grouped MoE probes

The [combined C check](results/microbench/qwen4-grouped.csv) on GPU 0 used both `-DTEST_Q35_GU16` and `-DTEST_Q35_COMPACT` with the same bench command below. It compared 824,180,736 words across 48 synthetic shapes, including padding, with zero differences. The one-warp setting here tests the kernel directly. The actual release dispatch keeps compact down off in that mode.

[Three Nsight Compute captures](results/ncu/qwen4-upstream-review-grouped.csv) of each projection confirmed the register and sector counts in C. Each row averages eight launches. At 16 rows with a 256-expert pool, the median time per launch across those captures was 174.62 → 140.43 µs for gate/up and 90.87 → 81.48 µs for down. Use the unprofiled data for speed estimates.

Compute Sanitizer reported no errors or hazards in six filtered runs of the combined probe. The two filters select the new gate/up and compact down specializations. Use 16 launches with `--launch-skip 0` or `--launch-skip 2208` to check eight layers each at 9 rows and 10 experts or 16 rows and 256 experts, respectively.

```bash
for tool in memcheck synccheck racecheck; do
    for skip in 0 2208; do
        compute-sanitizer --tool "$tool" --error-exitcode 9 \
            --kernel-name kns=k_moe_gu_gILi5ELi2E --kernel-name kns=k_moe_dn_gILb0ELi5ELb1E \
            --launch-count 16 --launch-skip "$skip" build/bench-grouped 1
    done
done
```

[Gate/up](patches/gate.patch) specializes the existing job loop to two eight-row tiles. [Down](patches/down.patch) lets unused columns of the first tile read the first active column. Both preserve the job list, every routed expert, the output strides and the order of the contributing operations. They exclude PP, sharded TP and the MTP layer. The flags are off by default.

Compile [the existing MoE bench](bench/moe_rows_bench.cu) against each patched source and generated include directory. Name the combined executable `build/bench-grouped` for the sanitizer commands above. Define `TEST_Q35_GU16` for gate/up or `TEST_Q35_COMPACT` for down. For example, from the lab root with `QE` pointing to the gate worktree, run

```sh
nvcc -std=c++20 -arch=sm_86 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
  -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -DTEST_Q35_GU16 -I"$QE/src" -I"$QE/build/gen" \
  -Xptxas=-v bench/moe_rows_bench.cu -o build/bench-gate
build/bench-gate 25
```

The [gate/up](results/microbench/qwen4-gate.csv) and [down](results/microbench/qwen4-down.csv) probes compare entire buffers, including padding. Each active row contributes nine experts including the shared one, four groups of 128 FP16 activations per expert, and 2,048 FP32 output values. Only read the changed kernel's timing columns in each file. For each shape the bench takes medians from 25 stock/candidate/candidate/stock rounds, timing eight layers per sample. Below are median kernel throughput changes across row counts 9–16 with eight-warp down, computed as stock time divided by candidate time minus one.

| Routing pool | Gate/up | Down |
|---:|---:|---:|
| 10 | +10.6% | −6.9% |
| 48 | +19.2% | +9.6% |
| 256 | +22.0% | +10.9% |

For [Nsight Compute](results/ncu/qwen4-upstream-moe.csv), pass `1` instead of `25`. Use `--clock-control none --cache-control none --launch-skip 2208 --launch-count 16` with the kernel filter `regex:k_moe_gu_g` or `regex:k_moe_dn_g` and the metrics in the CSV header. The first 46 cases each launch 48 matching kernels. The next 16 alternate stock and candidate across eight synthetic layers with 16 rows, a pool of 256 experts and eight-warp down. CSV entries are launch means, duration in ns. Profiler timings are excluded from inference rates.

[Nsight Systems](results/nsys/qwen4-upstream.csv) counts CUDA graph nodes per NVTX range over 32-token requests. At 4×K1 both grouped changes stay inactive. At 4×K2 and 8×K1 the new specializations replace 520 and 640 trunk launches respectively. At 8×K2 the full batch has 24 rows. Of 560 grouped trunk launches, 480 stay native and 80 switch as sessions finish.

The [PP exclusion check](results/nsys/qwen4-upstream-pp.csv) used both 3090s, stages 0–20 and 21–39, `FLASH_PAR=pp FLASH_PPB_PERSIST=1 FLASH_PPB_GROUPS=1`. A single group keeps the full 8×K1 and 4×K2 row counts eligible by shape. With the flags enabled we saw 1,189 original launches each of grouped gate/up and down per build across both devices. No new specialization ran. The output count is per request group and repeated for each device. This only checks dispatch and output, since the PP control and the two candidates used different n-gram placement.
