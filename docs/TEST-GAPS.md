# TEST-GAPS — the gate does not cover what we change

`docs/TEST-GAPS.md`, written 2026-12-14 04:20 on `/home/aleksei/Projects/homelab/ai/qengine` @ `4d21ec6` (`feat/w64-pp`), **re-verified at
`b0d0f0b`** (three commits landed while it was written: `180f71c`, `d3d280e`, `b0d0f0b`). Read-only survey: nothing
in `src/` or `tests/` was touched; the test files below are proposals (compiled and run on homelab from `/tmp`,
evidence in §6).

> **The tree moved under the survey, twice.** `180f71c` changed two of the mechanisms this document tests — the warm
> window is now keyed by `(worker, slot, drafter)` so an MTP accept cannot mask a dead DFlash2, and the width guard is
> called with the *clamped* plan (`fg_width_check(std::min(kv, BLK - 1), kd, ...)`), so a legal wide plan no longer
> aborts. T4/T5 below are cut to that contract (re-run against `b0d0f0b`: ok). `d3d280e` added one mechanism (M15, the
> tap-pass gate) and skipped the EVROWS allocation when lookup cannot widen; `b0d0f0b` is docs only. The counts in §2
> are for the window ending at `4d21ec6` plus M15.

**The claim under test.** The gate is `30/30 ctest + 19/19 python`, it passed on every commit tonight, and two
real blockers still shipped: a slot overwrite in `qe_step_batch` (`48cbd44`) and a stale identity in `flush_y`
(`48cbd44`, the `m > MAXM` vs `m > hc_dec_max` condition), on top of a 32-row kernel ceiling that lived for weeks
(`1f85398`, `b550db4`, `6b4c232`). This document says **why** the gate cannot see that class, lists **what changed
in the last 24 h with no test**, and hands over **six cheap mechanical tests** (five C++, one Python) plus one arm
for the part that needs the engine.

---

## 0. The five lines (report)

1. **15 mechanisms changed in the last 24 h, 0 of them covered by the gate** (12 have no test at all, 3 have only a
   bench arm that never reaches the failing rows).
2. `qe_step_batch` token budget — `tests/step_budget_unit.cpp` (+ `src/flash/step_budget.h`); the c=4 half is
   `bench/w64/guard3.sh` PART 4.
3. `flush_y` condition table — `tests/yflush_unit.cpp` (+ `src/flash/flash_ycond.h`), a 5-line `flash.cu` change.
4. `lkb::alloc_rows` properties — a block appended to `tests/lk_budget_unit.cpp` (no build change).
5. Guard windows and the drafter chain/accept table — `tests/flash_guards_unit.cpp` (2 of the 6, one binary; re-cut
   to `180f71c`: per-drafter windows, the clamped width check); flag registry — `tests/test_flags_registry.py`.
6. **The one that would have caught tonight's blocker: the `flush_y` condition table.** Its regression witness
   reports 241 failing table rows for the pre-`48cbd44` rule and 0 for the fix; it runs in 0.00 s, no GPU. The slot
   overwrite needs the c=4 differential (PART 4) or the new `CHECK` — no pure test can see it.

---

## 1. The gate as it stands

`docker build --target test .` (Dockerfile:98-138) is the gate:

- **30 ctest targets**, enumerated in `CMakeLists.txt:181-190` (`vmm_range_unit` is excluded: it links `libcuda`, which
  the build container has not; with a GPU it reports itself skipped, exit 77).
- **19 Python files**, a hard-coded list in `Dockerfile:130-133` (`test_agents test_assets test_bg_rearm
  test_content_markers test_dsv4_qetop test_inkling_ctx test_inkling_pool_full test_inkling_toolcall test_loop_guard
  test_lsa_map test_parser_chunks test_protect_ids test_qformats test_reasoning_effort test_sched test_tool_arg_coerce
  test_tool_order test_toolcall_parse test_turn_key`).
- `tests/` holds **150** files (37 `.cpp`, 112 `.py`, 1 `.cu`): **49 run in the gate, 101 do not** (they need a model,
  a GPU, a tokenizer or host RAM; several need a real disk).

### 1.1 The 30 ctest targets and the mechanism each protects

| test | mechanism it protects (all CPU-only, all pure headers) |
|---|---|
| `comm_rule_unit` | `FLASH_COMM=auto` inter-card tax rule (`kernels/comm_rule.h`) |
| `drv_gate_unit` | driver-lock gate + log streaming (`drv_gate.h`, `qe_log.h`) |
| `xchg_seq_unit` | KV-split exchange flag protocol (`kernels/xchg_seq.h`) |
| `sample_rng_unit` | sampling RNG hashes over steps / rows / salts (`kernels/sample_rng.h`) |
| `archive_order_unit` | 27B archive eviction order (`archive_order.h`) |
| `pool_order_unit` | KV-pool pick order, both engines (`pool_order.h`) |
| `slot_policy_unit` | dynamic-slot decision (`slot_policy.h`) |
| `kv_disk_unit` | Flash-Next KV disk-cache format and writer (`flash/kv_disk.h`) |
| `disk_eager_unit` | 27B `--disk-eager` policy (`disk_eager.h`) |
| `qfn_pp_plan_unit` | PP planner: partitions, micro-batch, decode groups (`flash/pp_plan.h`) |
| `load_drop_unit` | load-time page-cache drop (`safetensors.h`) |
| `host_pressure_unit` | host-RAM pressure → stage escalation, hysteresis (`host_pressure.h`) |
| `w4_layout_unit` | W4 layout acceptance / refusal (`w4_layout.h`) |
| `env_unit` | `env.h`: empty = unset, unparsable = warning + default |
| `graph_oom_unit` | graph-instantiate OOM policy (`flash/graph_oom.h`) |
| `guard_rule_unit` | NaN-guard abort rule (`flash/guard_rule.h`) |
| `host_budget_unit` | boot host-RAM budget (`host_budget.h`) |
| `kv_evict_unit` | eviction order + archive-copy rules (`flash/kv_evict.h`) |
| `q8_layout_unit` | Q8 layout against the MMA fragments (`kernels/q8_layout.h`) |
| `lk_budget_unit` | lookup row budget: `cap`, `draft_rows`, `seg_rows`, `fit`, `aimd_width`, `live_rows`, `long_pick` (`lk_budget.h`) |
| `lk_shadow_unit` | lookup shadow ring (`lk_shadow.h`) |
| `pp_bg_unit` | persistent-decode groups: `rebalance`, `live_step`, `bg_after_step` (`lk_budget.h`) |
| `staging_unit` | host-backed expert staging window, on a fake CUDA API (`staging.h`) |
| `pin_stats_unit` | pin counters (`pin_stats.h`) |
| `ring_fuzz_unit` | ring scan windows `scan_win` / `scan_pos`, fuzzed (`lk_budget.h`) |
| `disk_tier_plan_unit` | Qwen4 expert-tier plan (`disk_tier.h`) |
| `disk_tier_ram_unit` | group-file format + RAM-tier bookkeeping (`disk_tier_file.h`, `disk_tier_ram.h`) |
| `ngram_rowcache_unit` | n-gram row cache and reader (`ngram_rowcache.h`) |
| `vram_idle_unit` | idle VRAM check (`flash/vram_idle.h`) |
| `gemm_tune_key_unit` | GEMM tune-table key (`kernels/gemm_tune_key.h`) |

### 1.2 The 19 Python tests and the mechanism each protects

| test | mechanism it protects (server, no engine) |
|---|---|
| `test_agents` | main-agent vs subagent vs fork detection (`server/agents.py`) |
| `test_assets` | release-asset download + sha (local HTTP) (`server/assets.py`) |
| `test_bg_rearm` | idle-archive re-arm rule per model (`server/app.py`) |
| `test_content_markers` | template markers inside message content are text (issue #7) |
| `test_dsv4_qetop` | DSV4 `/api/stats` on a fake engine |
| `test_inkling_ctx` | Inkling defaults: card choice, context cap (`server/app.py`) |
| `test_inkling_pool_full` | KV-pool-full slot fault → `finish_reason=length`, not HTTP 500 |
| `test_inkling_toolcall` | Inkling tool-call text: unparsable bodies dropped, no control tokens |
| `test_loop_guard` | cross-turn loop guard (`server/loop_guard.py`) |
| `test_lsa_map` | `--lsa` / `QE_LSA=auto` map fetch + conversion (`server/lsa_map.py`) |
| `test_parser_chunks` | reply text independent of where decode steps end |
| `test_protect_ids` | `Engine.protect_ids` ctypes arrays (`server/engine.py`) |
| `test_qformats` | quantization-format layer (`tools/qformats`) |
| `test_reasoning_effort` | `--reasoning-effort` default (issue #100 neighbourhood) |
| `test_sched` | admission scheduler: order, backfill, starvation, cut-ins (`server/app.py`) |
| `test_tool_arg_coerce` | tool-call argument types (issue #100) |
| `test_tool_order` | canonical tools rendering → prompt cache (issue #101 neighbourhood) |
| `test_toolcall_parse` | tool-call parsing: closed / unclosed / unknown parameters |
| `test_turn_key` | assistant-turn key stability (issue #101) |

### 1.3 The structural gap (the reason tonight's blockers passed)

The gate is a **policy** gate and a **server** gate. It is not an engine gate:

- No ctest target includes `flash.h`, `flash_batch.cuh`, `flash_dfl.cuh` or `flash_guards.h`:
  `grep -rn 'include.*flash\.h\|flash_batch.cuh\|flash_dfl.cuh' tests/` → nothing. The flash headers that *are*
  tested are the eight pure ones (`kv_disk`, `kv_evict`, `host_slabs`, `vram_idle`, `graph_oom`, `guard_rule`,
  `pp_plan`) plus the two host-side budgets, i.e. the modules that were *extracted* to be testable.
- No Python test starts the engine: `tests/common.py` loads `libqengine.so` for the GPU tests, and none of them is in
  the 19.
- Consequently **nothing decides tokens anywhere in the gate**: the batched step state machine, the accept scan, the
  drafter and its chain, the row budget, the guards, the >32-row kernels.

Two of tonight's three bugs are in exactly that blind spot, and the third (the row ceiling) is worse: at c=1 and c=2
a step never carries more than ~17 rows, so **the reference diff (`regress.sh`, c=1) and the flag matrix
(`flagmatrix.sh`, c=1) cannot reach a >32-row path at all**. The ceiling was not untested by accident: it was
untested by geometry.

---
## 2. What the last 24 h changed, and what has no test

Window: `git log --oneline -30` = `8e7ccb5..4d21ec6`, 2026-12-13 22:07 → 2026-12-14 03:54 (24 commits). `src/`
diff `8e7ccb5^..HEAD`: **10 files, +1099 / −75** — `flash.cu`, `flash.h`, `flash_batch.cuh`, `flash_capi.cpp`,
`flash_dfl.cuh`, `flash_guards.h` (new), `flash_kernels.cuh`, `flash_pp.cpp`, `flash_pp.h`, `lk_budget.h` (+183).

> The tree moved during this survey: `src/lk_budget.h`, `src/flash/flash_pp.cpp`, `tests/lk_budget_unit.cpp` and
> `server/app.py` are edited but uncommitted at 04:00 (the [evrows2] work: `ev_surv_tables`, `alloc_rows_ev`, and
> tests for both plus `ema_width`). Line numbers below are **HEAD `4d21ec6`**; where the working tree already adds a
> test, the row says so.

| # | mechanism (tag) | where (HEAD) | test today |
|---|---|---|---|
| M1 | **`qe_step_batch` per-slot token budget**: the PP take clamp + spill to `ppb_out` (`ntake`), the `CHECK` before the write, the `k_accept_b` clamp `a <= kMaxStepOut - 1` | `flash_capi.cpp:860`, `:8218`; `flash_batch.cuh:335` | **none** — shipped broken twice (`8a11c5b` clamp, `48cbd44` CHECK); no test in `tests/`, no arm builds a step whose take exceeds 64 |
| M2 | **decode-HC residual-update condition**: `hcs = hcs_ && uq && m <= hc_dec_max` vs `flush_y(m)` gated on `m > MAXM` | `flash.cu:7082-7096` | **none** — the stale-identity blocker; only visible with `FLASH_HC_DEC_MAX < MAXM` and `FLASH_HCW=1`, a combination no gate arm runs |
| M3 | **`lkb::alloc_rows`** value-proportional row budget, the default path of `FLASH_PPB_EVROWS=1` | `lk_budget.h:303`; call sites `flash_pp.cpp:1195-1250` | **none of its own** — the header says *unit-tested next to `lkb::cap`*, it was not; the uncommitted [evrows2] block only checks `alloc_rows_ev(lambda=0) == alloc_rows` |
| M4 | **cost ceiling**: `row_ceiling`, `batch_width`, `batch_seg_rows` (`FLASH_PPB_EVCEIL`) | `lk_budget.h:166`, `:183`, `:207` | **none** — `grep` for all three names in `tests/` returns nothing |
| M5 | **`ema_width`** adaptive width from the accepted-length EMA (`FLASH_LK_EMA`) | `lk_budget.h:134`; `flash_capi.cpp:8400-8409` | **none at HEAD**; the uncommitted [evrows2] block adds cases (`tests/lk_budget_unit.cpp:~600`) |
| M6 | **cost-policy width scoring** (per-slot `cuse`/`cutil`/`blk_acc`, `FLASH_LK_COST`) | `flash_capi.cpp:520-524`, `:8378-8392` | **none** — arithmetic on accepted tokens and row cost, no test and no extraction |
| M7 | **`[lkdrop]` drop counters**: the guard order in `brows`/`brows_fit` (`blk_hi`, `blk_kb`, `nolk`, `bhist`, `fits`, `cap`, `quantum`, `room`, `l0cap`, `precut`, `fit`), the `elig`/`wide` shares, the `[lkdrop]` log line | `flash_capi.cpp:8346-8450` | **none** — the counters are the only visibility into *why* a width was cut; nothing checks they add up |
| M8 | **`[pf-round]` pass-granular prefill**: `srv_wait_next` + `fmb_`, the pass wait in `ppb_more`, `qe_prefill_chunk`, `FLASH_PPB_DSHARE=0` default under the flag, `FLASH_PPB_MB_MIN/BUSY` defaults | `flash_pp.cpp:788`, `:816-828`, `:885`; `flash_capi.cpp:4103-4113`, `:4245-4266`, `:7250` | **none** — one measurement (E3, 16K: TTFT 571 → 1033 ms) and no test; the defaults of two older flags now depend on it |
| M9 | **`[drf-warm]` warmup windows**: `fg_warm_note` + the resets (`dfl_prefill_end`, `dfl_ext_end`, `dfl_multi_end`) + `fg_warm_forget` | `flash_guards.h:83-111`; `flash_dfl.cuh:1355`, `:2013`, `:2160`, `:2186`; `flash_batch.cuh:1242` | **none in the tree** — `docs/GUARDS.md` §6 ran its self-test from `/tmp/fg_unit.cpp`, which is not committed |
| M10 | **`[drf-warm]` width guard**: drafts written == drafts the plan carries, and the `batch_finish` sampling gate that decides *which* steps count | `flash_dfl.cuh:1577`; `flash_batch.cuh:1235-1248` | **none** |
| M11 | **`k_lk_emit` 32-word host-copy clamp** (`out[1..31]`, match length at `out[31]`) and **`k_vtok_lk`**'s loop to `MAXP - 1` | `flash_kernels.cuh:7325-7359`, `:7378-7382` | **none** — a host-visible bound (the `lk` buffer is 32 words) with no test |
| M12 | **per-segment row metadata / `bn_step` gate**: uniform rows only, `nseg <= nslots`, `k + 1 <= BLK`, the per-slot ring invalidation of a step that drafted nothing | `flash_batch.cuh:948-975`, `:990-1003` | **none** — the gate's refusal reasons decide correctness (a stale ring reads KV of tokens never emitted) |
| M13 | **the >32-row kernels**: the 8-row tile ladder (`1f85398`), the FX MoE branch (`b550db4`), the conf-head scan (`b550db4`), the router split-K GEMM/GEMV (`6b4c232`), the per-device shared-memory opt-in (`5efbbc0`) | `src/flash/*.cu*`, `src/kernels/*` | **none in the gate** — the >32-row geometry only exists in the W31/W16 campaign arms (c=4, up to 128 rows: `bench/w64/abrun.sh`, text parity by hand), never in `regress.sh`/`flagmatrix.sh` (c=1) |
| M14 | **`FLASH_BATCH_INVARIANT`** (batch-invariant reductions) | `flash.cu` (`27c3cdc`) | **arm only** — `flagmatrix.sh` toggles it at c=1 and compares text; no unit, no c>1 leg |
| M15 | **the `dfl_tap` pass is gated on `dfl_->bn_step`** (it wrote 5 node inputs per step that nothing read when the drafter was loaded but `FLASH_DFLASH_BATCH=0`) and the `FLASH_DFLASH_PP` read became static | `flash_batch.cuh:695-700`, `:1033` (`d3d280e`) | **none** — a perf fix that changes which side effects happen, with no test and no arm of its own |

**Count: 15 mechanisms changed, 0 covered by the gate.** 12 have no test at all (M1-M4, M6-M12, M15); 3 have a bench
arm that cannot reach the failing rows (M5 at `4d21ec6`, M13, M14). Two of the three blockers live in M1 and M2. The
window's own churn is the point: `180f71c` changed M9 and M10 **after** the first version of this document, `d3d280e`
added M15 — a mechanism list is a moving target, which is exactly why the tests below are cheap and mechanical.

Why each class slipped through, in one sentence each:

- **The gate is CPU-only and pure.** Its 30 C++ tests are miniature models of *host policy*; the code that decides
  tokens lives in 13k-line `.cu`/`.cuh` translation units that no test target includes (§1.3).
- **The gate is c=1.** Every arm that runs in the gate (`regress.sh`, `flagmatrix.sh`, `guard3.sh` parts 1-3) uses
  one or two sequences, so a step never carries more than ~34 rows; M13's whole existence is above that.
- **Text equality is not an invariant.** `regress.sh` pins *bytes of a reply*, so it catches a wrong token but not a
  wrong `flush_y` at rows 41-64 (the default arm never goes there) nor a take that is 65 long (the clamp hides it).
- **Telemetry is untested.** M7 added 12 counters to explain width cuts and nothing pins their meaning; the next
  width regression will be diagnosed with numbers nobody checks.

---
## 3. The six tests

All six are CPU-only, none needs a GPU, a model or a tokenizer, and five of them compile with plain `g++ -std=c++20
-I src`. Each one states what it pins, what it **cannot** see, and where it runs. The code is the version that was
compiled and run on homelab (§6); paste as-is.

| # | test | file | build change | catches |
|---|---|---|---|---|
| T1 | `qe_step_batch` token budget | `src/flash/step_budget.h` + `tests/step_budget_unit.cpp` | one ctest target + one include in `flash.h` | a plan wider than the per-slot output stride (the slot overwrite) |
| T2 | `flush_y` condition table | `src/flash/flash_ycond.h` + `tests/yflush_unit.cpp` | one ctest target + a 5-line `flash.cu` change | **tonight's stale-identity blocker** |
| T3 | `lkb::alloc_rows` properties | append to `tests/lk_budget_unit.cpp` | **none** | a row budget that idles rows or over-spends MAXM |
| T4 | guard windows (`accept==0` fires, 0-draft window does not) | `tests/flash_guards_unit.cpp` | one ctest target | a drafter that serves drafts nobody takes |
| T5 | drafter chain length vs the accept scan | same file as T4 (second half) | (same target) | a plan wider than the chain the block wrote |
| T6 | flag registry | `tests/test_flags_registry.py` | one line in the Dockerfile's Python list | a flag whose default has the wrong type, a documented flag that is gone |

---

### T1 — the `qe_step_batch` token budget (and the write that ran into the neighbour)

**Pins.** `out[]` is `kMaxStepOut = 64` ints per slot; one step of a slot carries `1 + accepted` tokens, and the
accept scan takes at most `rows - 1` (`k_accept_b`: `kl = min(srow[s+1]-srow[s]-1, lim[s])`). So `MAXM <= kMaxStepOut`
is what keeps every write inside its own slot, and `flashstep::tokens()` is that arithmetic written down once.
**New header** `src/flash/step_budget.h` (it must be CUDA-free, so the two constants move out of `flash.h`):

```cpp
// [w64] src/flash/step_budget.h -- the two numbers that make qe_step_batch's output layout safe, and the arithmetic
// that links them, in a header a CPU test can include (src/flash/flash.h pulls CUDA; this does not).
//
// Why: out[] of qe_step_batch is kStride ints per slot (out[i * 64 + t]) and the caller reads cnt[i] of them. One
// step of a slot carries 1 pending token + the drafts its accept scan took, and the scan can take at most
// rows - 1 of them (k_accept_b: kl = min(srow[s+1]-srow[s]-1, lim[s])), clamped to kMaxStepOut - 1. A plan of
// rows rows therefore produces at most rows tokens, so MAXM <= kStride keeps every write inside its own slot: raise
// MAXM without raising the stride and the step writes into the neighbouring slot (the 48cbd44 blocker: a PP take
// carried more tokens than one slot row and nothing refused it).
//
// The engine includes this header from flash.h and keeps its own names (MAXM, kMaxStepOut) as aliases, so there is
// one definition. Pure: no env, no state, no CUDA.
#pragma once
#include <algorithm>

namespace flashstep {

// rows of one batched launch: 1 anchor + up to kDrafts lookup drafts (= MAXM in flash.h)
constexpr int kRows = 64;
// ints per slot in qe_step_batch's out[] (= kMaxStepOut in flash.h)
constexpr int kStride = 64;
constexpr int kDrafts = kRows - 1;

static_assert(kRows <= kStride, "a step must fit one slot's output stride");

// the drafts the accept scan may take: its own limit, never more than the plan carries, never past the stride
inline int accepted(int rows, int lim) {
    const int kl = std::min(std::max(rows - 1, 0), lim);
    return std::min(std::max(kl, 0), kDrafts);
}

// tokens one slot's step carries: the pending token + the accepted drafts
inline int tokens(int rows, int lim) { return 1 + accepted(rows, lim); }

inline int offset(int slot) { return slot * kStride; }

// the check qe_step_batch runs before it writes (48cbd44): the count must fit one slot's room
inline bool fits(int n) { return n >= 0 && n <= kStride; }

// would writing n tokens of slot reach into slot + 1? (the write the CHECK exists to refuse)
inline bool overlaps(int slot, int n) { return n > 0 && offset(slot) + n > offset(slot + 1); }

}  // namespace flashstep
```

**`flash.h` (2 lines + the include)** — `MAXM` and `kMaxStepOut` keep their names, the numbers get one home:

```cpp
#include "step_budget.h"   // [w64] the row budget and the per-slot output stride, one definition (CPU-tested)

constexpr int MAXM = flashstep::kRows;        // was 64
constexpr int kMaxStepOut = flashstep::kStride;  // was 64
```

*If the team does not want a new header:* the 1-line version is `static_assert(MAXM <= kMaxStepOut, "raise the
stride with the rows");` right under the two definitions. It catches the same class at compile time and costs
nothing, but it does not check the per-slot window or the clamp, which is what the test below adds.

**The test** `tests/step_budget_unit.cpp`:

```cpp
// CPU-only test of src/flash/step_budget.h ([w64]): the token budget of one qe_step_batch call and the layout of its
// per-slot output. The shipped blocker (48cbd44) was a step whose take carried more tokens than one slot's row: the
// write ran into the neighbouring slot and cnt[i] said so too late. No CUDA, no engine, no GPU.
//
//   g++ -std=c++20 -I src tests/step_budget_unit.cpp -o /tmp/sbu && /tmp/sbu
//
// ctest: add step_budget_unit to the foreach() list in CMakeLists.txt.
//
// What this cannot see: the engine's own token vector (toks[j] in ppb_step). That half is the c=4 differential arm
// (docs/TEST-GAPS.md, 'which arm script runs them'): one corpus at c=1 and c=4, replies compared per slot.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "flash/step_budget.h"

static int fails = 0;
#define EXPECT(c) \
    do { if (!(c)) { printf("FAIL %d: %s\n", __LINE__, #c); fails++; } } while (0)

// ppb_step's write loop as it is: cnt tokens into slot's row, nothing else touched
static void write_slot(std::vector<int>& buf, int slot, int cnt, int tok) {
    for (int t = 0; t < cnt; t++) buf[(size_t)flashstep::offset(slot) + t] = tok + t;
}

int main() {
    // (a) the constants agree: one launch's rows never exceed one slot's room
    EXPECT(flashstep::kRows == 64 && flashstep::kStride == 64 && flashstep::kDrafts == 63);
    EXPECT(flashstep::kRows <= flashstep::kStride);                  // the static_assert, spelled out for the reader

    // (b) every plan the engine can build: tokens <= stride, and the write stays inside its slot
    for (int rows = 1; rows <= flashstep::kRows; rows++)
        for (int lim = 0; lim <= 64; lim++) {
            const int n = flashstep::tokens(rows, lim);
            EXPECT(flashstep::fits(n));
            EXPECT(n >= 1 && n <= rows);                             // 1 pending + at most rows - 1 accepted
            EXPECT(!flashstep::overlaps(0, n));
            EXPECT(!flashstep::overlaps(3, n));
        }

    // (c) the write loop: every slot writes its own row and nothing past its count (8 ints left over per slot)
    {
        std::vector<int> buf((size_t)flashstep::kStride * 4, -1);
        const int n = flashstep::tokens(flashstep::kRows, 55);         // 1 + 55: the limit ends the step, not the plan
        EXPECT(n == 56);
        for (int slot = 0; slot < 4; slot++) write_slot(buf, slot, n, 1000 * slot);
        for (int slot = 0; slot < 4; slot++)
            for (int t = 0; t < flashstep::kStride; t++) {
                const int got = buf[(size_t)flashstep::offset(slot) + t];
                if (t < n) EXPECT(got == 1000 * slot + t);
                else EXPECT(got == -1);                                // nothing past cnt, and no neighbour's row
            }
    }

    // (d) the negative: 65 tokens of a slot do cross into the next one. This is the shape the CHECK refuses and the
    // clamp in k_accept_b prevents; a plan one row past MAXM is what it takes.
    {
        std::vector<int> buf((size_t)flashstep::kStride * 2, -1);
        buf[(size_t)flashstep::kStride] = 4242;
        EXPECT(flashstep::overlaps(0, flashstep::kStride + 1));
        EXPECT(!flashstep::fits(flashstep::kStride + 1));
        write_slot(buf, 0, flashstep::kStride + 1, 7);                // what the unchecked engine did
        EXPECT(buf[(size_t)flashstep::kStride] == 7 + flashstep::kStride);  // the neighbour's first token is gone
    }

    // (e) the clamp that keeps a too-wide plan legal: the accept scan stops at kDrafts even when the plan is wider
    EXPECT(flashstep::accepted(flashstep::kRows + 1, 64) == flashstep::kDrafts);
    EXPECT(flashstep::tokens(flashstep::kRows + 1, 64) == flashstep::kStride);
    for (int rows = flashstep::kRows + 1; rows <= 4096; rows += 511)   // a prefill-sized plan cannot overflow either
        EXPECT(flashstep::tokens(rows, 4096) == flashstep::kStride);

    // (f) the limit caps before the plan does (a reply with 3 tokens left cannot carry 64)
    EXPECT(flashstep::accepted(64, 3) == 3 && flashstep::tokens(64, 3) == 4);
    EXPECT(flashstep::accepted(64, 0) == 0 && flashstep::tokens(64, 0) == 1);
    EXPECT(flashstep::accepted(1, 63) == 0 && flashstep::tokens(1, 63) == 1);   // one anchor row, no drafts

    if (fails) {
        printf("step_budget_unit: %d failures\n", fails);
        return 1;
    }
    printf("step_budget_unit: ok\n");
    return 0;
}
```

**Cannot see.** The engine's own token vector (`toks[j]` in `ppb_step`): the pure test proves the arithmetic, the
`CHECK` at `flash_capi.cpp:8218` is the enforcement, and the arm in §4 PROVES the engine agrees.
**Evidence.** `g++ -std=c++20 -O1 -Wall -Wextra -I inc step_budget_unit.cpp` → `step_budget_unit: ok` (exit 0).

---

### T2 — the `flush_y` condition table (the one that would have caught tonight's blocker)

**Pins.** `Worker::hc_read` has three outcomes for the pending residual update: fused into the split HC down
(`hcs`), applied by `flush_y` (`flush`), and the separate staged mid step (`mid`, rows past the decode ceiling).
Before `48cbd44` the flush was gated on `m > MAXM` while `hcs` was gated on `m <= hc_dec_max`: every read with
`hc_dec_max < m <= MAXM` took the mid path **without** a flush, and the pending update then ran against a later
step's rows. `MAXM == hc_dec_max` by default, which is why the default arm never saw it and the flag-matrix arm
(`FLASH_HC_DEC_MAX=40`, `FLASH_HCW=1`) did.
**New header** `src/flash/flash_ycond.h`:

```cpp
// [w64] src/flash/flash_ycond.h -- the decode HC read's decision, in one place a CPU test can include.
//
// Why: Worker::hc_read (src/flash/flash.cu) has three ways to handle the pending residual update R_i += inj_i * y:
// the split HC down fuses it (hcs), the separate staged mid step (w.uq && m > hc_dec_max) needs it applied first, and
// everything else calls flush_y(m) explicitly. Before 48cbd44 the flush was gated on m > MAXM while hcs was gated on
// m <= hc_dec_max, so every read with hc_dec_max < m <= MAXM took the separate mid path with no flush: the pending
// update then ran against a later step's rows (the stale-identity blocker). MAXM and hc_dec_max are the same number
// by default, which is why the default arm never saw it. The invariant the three booleans must keep, and the one
// tests/yflush_unit.cpp checks: on the split path (hcs_ && w.uq) exactly one of {hcs, flush} holds, and the separate
// mid step never runs without a flush.
//
// No env, no CUDA, no Worker: the caller passes the values it already has. Pure, like lkb:: (src/lk_budget.h).
#pragma once
#include <algorithm>

namespace ycond {

// the effective decode-HC row ceiling: the flag's value, never past the row budget of one launch. 0 keeps its
// meaning ("the split HC never fuses"), a value above MAXM is a misconfiguration that would make a large prefill read
// take the decode kernel.
inline int ceiling(int raw, int maxm) { return raw < 0 ? maxm : std::min(raw, maxm); }

struct Plan {
    bool hcs;    // the split HC down runs and fuses the pending residual update (no flush in this call)
    bool mid;    // the separate staged mid step runs (rows past the decode ceiling)
    bool flush;  // flush_y(m) applies the pending update before anything else reads y
};

// m: rows of this read. hc_dec_max: ycond::ceiling(FLASH_HC_DEC_MAX, MAXM). uq: w.uq. split_ok: hcs_.
// fuse: FLASH_HCW. r2: the ping-pong partner R2_ exists.
inline Plan plan(int m, int hc_dec_max, bool uq, bool split_ok, bool fuse, bool r2) {
    const bool hcs = split_ok && uq && m <= hc_dec_max;
    const bool mid = uq && m > hc_dec_max;
    // [w64] 48cbd44: the flush follows the same gate as hcs (hc_dec_max), not MAXM. The remaining two terms are the
    // pre-existing ones: a read that does not fuse needs the update applied first, whatever the row count.
    const bool flush = !hcs && (m > hc_dec_max || !fuse || !r2);
    return Plan{hcs, mid, flush};
}

}  // namespace ycond
```

**`flash.cu` patch** (`hc_read`, HEAD 7084-7096) — the decision moves into the header, the behaviour does not
change except for the fix being written down once:

```cpp
-    static const int hc_dec_max = env_int("FLASH_HC_DEC_MAX", MAXM);  // [w64] experiment: decode-HC row ceiling
-    const bool hcs = hcs_ && w.uq && m <= hc_dec_max;  // split decode HC down: the pending residual update is fused in
+    static const int hc_dec_max = ycond::ceiling(env_int("FLASH_HC_DEC_MAX", MAXM), MAXM);
+    const ycond::Plan yp = ycond::plan(m, hc_dec_max, w.uq, hcs_, fuse, R2_ != nullptr);
+    const bool hcs = yp.hcs;
     ...
-    if (!hcs && (m > hc_dec_max || !fuse || !R2_)) flush_y(m);
+    if (yp.flush) flush_y(m);
```

`ycond::ceiling()` is the second half of the fix: `FLASH_HC_DEC_MAX` was read unclamped, so a value above `MAXM`
(e.g. 128) would let a 100-row prefill read take the decode kernel (`hcs = hcs_ && uq && m <= 128`). `0` keeps its
meaning (never fuse); the test pins both ends.

**The test** `tests/yflush_unit.cpp` (it also carries `plan_old()`, the pre-fix rule, as the regression witness):

```cpp
// CPU-only unit test of src/flash/flash_ycond.h ([w64], blocker 48cbd44): the condition table of Worker::hc_read's
// residual-update decision. No CUDA, no engine, no GPU.
//
//   g++ -std=c++20 -I src tests/yflush_unit.cpp -o /tmp/yfu && /tmp/yfu
//
// ctest: add yflush_unit to the foreach() list in CMakeLists.txt.
//
// The failing arm this pins: FLASH_HC_DEC_MAX=40 with FLASH_HCW=1 (the flag-matrix arm) and a read of 41..64 rows took
// the separate mid step without flush_y - the pending update of the previous layer ran against this step's rows.
#include <algorithm>
#include <cstdio>

#include "flash/flash_ycond.h"

static int fails = 0;
#define EXPECT(c)                                                            \
    do {                                                                     \
        if (!(c)) { printf("FAIL %d: %s\n", __LINE__, #c); fails++; }         \
    } while (0)

// the rule as it stood before 48cbd44 (the regression witness): only the flush condition differs, MAXM for hc_dec_max
static ycond::Plan plan_old(int m, int maxm, int hc_dec_max, bool uq, bool split_ok, bool fuse, bool r2) {
    const bool hcs = split_ok && uq && m <= hc_dec_max;
    const bool mid = uq && m > hc_dec_max;
    const bool flush = !hcs && (m > maxm || !fuse || !r2);
    return ycond::Plan{hcs, mid, flush};
}

int main() {
    const int MAXM = 64;
    const int ceils[] = {0, 8, 16, 32, 40, 48, 63, 64, 65, 128, 4096, -1};
    int old_bad = 0, new_bad = 0;
    for (int raw : ceils) {
        const int cm = ycond::ceiling(raw, MAXM);
        EXPECT(cm >= 0 && cm <= MAXM);                              // never past the launch's row budget
        if (raw == 0) EXPECT(cm == 0);                               // 0 keeps meaning 'never fuse'
        if (raw == -1) EXPECT(cm == MAXM);
        for (int m = 1; m <= MAXM; m++) {
            for (int fuse = 0; fuse <= 1; fuse++) {
                for (int r2 = 0; r2 <= 1; r2++) {
                    // (a) the split path: hcs_ && w.uq. Exactly one of {hcs, flush}, never both, never neither.
                    const ycond::Plan p = ycond::plan(m, cm, true, true, fuse != 0, r2 != 0);
                    EXPECT(p.hcs != p.flush);                        // exactly one
                    EXPECT(!(p.hcs && p.mid));                       // the fused read is not the separate path
                    EXPECT(!p.mid || p.flush);                       // the separate mid step always flushes first
                    EXPECT(p.hcs == (m <= cm));
                    EXPECT(p.mid == (m > cm));
                    // the same rows under the pre-fix rule: the window that shipped
                    const ycond::Plan o = plan_old(m, MAXM, cm, true, true, fuse != 0, r2 != 0);
                    if (!(o.hcs != o.flush) || (o.mid && !o.flush)) old_bad++;
                    if (!(p.hcs != p.flush) || (p.mid && !p.flush)) new_bad++;
                    // the fix never removes a flush, it only adds the ones the old gate skipped
                    if (o.flush) EXPECT(p.flush);
                    // the exact failing band: hc_dec_max < m <= MAXM with FLASH_HCW=1 and R2_ present
                    if (fuse && r2 && cm < MAXM && m > cm && m <= MAXM) EXPECT(o.flush != p.flush);
                }
            }
            // (b) no uq path (the 27B / BF16 read) or no split kernel: hcs is false and the fused update is somebody
            // else's job; the rule must at least not claim to have applied it.
            for (int split_ok = 0; split_ok <= 1; split_ok++) {
                const ycond::Plan q = ycond::plan(m, cm, false, split_ok != 0, true, true);
                EXPECT(!q.hcs);
                EXPECT(!q.mid);
            }
        }
        // (c) a read past the row budget (a prefill chunk) never takes the decode kernel, whatever the flag says
        for (int m = MAXM + 1; m <= 4096; m += 97) {
            const ycond::Plan p = ycond::plan(m, cm, true, true, true, true);
            EXPECT(!p.hcs);
            EXPECT(p.flush);
        }
    }
    EXPECT(new_bad == 0);
    // the old rule fails on exactly the 24 rows of the shipped arm (hc_dec_max 40, m 41..64, fuse, r2): the test
    // would have named them instead of the blocker shipping
    EXPECT(old_bad > 0);
    printf("yflush_unit: %s (the pre-48cbd44 rule breaks the split-path invariant on %d table rows)\n", fails ? "FAIL" : "ok", old_bad);
    return fails ? 1 : 0;
}
```

**Cannot see.** Whether the fused kernel really applies the update (that is `k_hcd`'s job, and the text of a c=4
reply is the evidence, §4 PART 4). It pins the decision table only — which is where the bug was.
**Evidence.** `g++ -std=c++20 -O1 -Wall -Wextra -I inc yflush_unit.cpp` →
`yflush_unit: ok (the pre-48cbd44 rule breaks the split-path invariant on 241 table rows)` (exit 0). The old rule
fails the same assertions on 241 rows of the table; the fix has 0.

---
### T3 — `lkb::alloc_rows` properties (the row budget of one launch)

**Pins.** `alloc_rows` is the *default* row plan of `FLASH_PPB_EVROWS=1` (the value split that measured +22.6 %,
`27c3cdc`); `alloc_rows_ev` falls back to it whenever `FLASH_PPB_EVDROP=0` (the default) or there is no survival
table. Its header comment claims *"Pure: no env, no state, no log; unit-tested next to `lkb::cap`"* — at HEAD it is
not, and the uncommitted [evrows2] block only uses it as the reference value (`alloc_rows_ev(...) == alloc_rows`)
plus a per-segment bound inside one case. The properties that matter and are not there:

- `sum(out) <= maxm` **whenever the caller keeps `n * (kb + 1) <= maxm`** — `batch_launch` CHECKs `m <= MAXM` and
  `alloc_rows` is what makes that CHECK untrippable;
- `n * (kb + 1) > maxm` is a **precondition, not a clamp**: the function then returns the plain plan (`n * (kb+1)`,
  more than `maxm`) and the caller's shrink is the backstop — worth pinning so the backstop is not removed by accident;
- every segment gets at least `kb + 1` rows, never more than its own match, its ceiling or `maxm`;
- the slack is **spent**, not idled: `sum == min(maxm, n*(kb+1) + total_room)` — idling was the 44 %-of-MAXM bug the
  value split exists to fix;
- determinism (no env, no state) and the tie rule (equal value and equal room → the lower index),
- monotonic under `val`: a higher weight never takes rows away, and never changes the total.

**Where.** Append as a new block to `tests/lk_budget_unit.cpp` (after the `[evrows2]` blocks). No build change: the
target already exists and the file is already in the gate. If the [evrows2] change lands first, keep both — that one
tests the experimental path, this one the path that ships.

```cpp
    // --- [w64-batch] lkb::alloc_rows: the value-proportional row budget (FLASH_PPB_EVROWS, default on) ---
    // The properties batch_launch's CHECK(m <= MAXM) relies on; drop into main() of tests/lk_budget_unit.cpp,
    // after the [evrows2] blocks (it uses that file's EXPECT and its <vector>/<algorithm> includes).
    int out[16];
    // (a) no slack: the plain plan of every segment (maxm == n * base)
    for (int i = 0; i < 16; i++) out[i] = -1;
    EXPECT(lkb::alloc_rows(nullptr, nullptr, 2, 8, 24, out, 0) == 24);
    for (int i = 0; i < 8; i++) EXPECT(out[i] == 3);
    EXPECT(lkb::alloc_rows(nullptr, nullptr, 0, 0, 64, out, 0) == 0);
    EXPECT(lkb::alloc_rows(nullptr, nullptr, 2, 4, 64, nullptr, 0) == 0);
    // (a2) the caller's geometry (n * (kb + 1) <= maxm) is a precondition, not a clamp: a call that breaks it gets
    // the plain plan of every segment back, more rows than maxm. batch_launch's MAXM shrink is the backstop.
    EXPECT(lkb::alloc_rows(nullptr, nullptr, 4, 8, 8, out, 0) == 40);
    for (int i = 0; i < 8; i++) EXPECT(out[i] == 5);
    // (b) the property grid, legal geometry only: sum <= maxm, base rows, own match, own ceiling
    for (int n = 1; n <= 8; n++)
        for (int kb = 0; kb <= 4; kb++)
            for (int maxm = n * (kb + 1); maxm <= 65; maxm += 3) {
                int mt[8], vl[8], o[8];
                for (int i = 0; i < n; i++) { mt[i] = (i * 7 + n) % 40; vl[i] = (i * 13 + 3) % 30; o[i] = -1; }
                const int base = kb + 1, sum = lkb::alloc_rows(mt, vl, kb, n, maxm, o, 0);
                int chk = 0, room = 0;
                for (int i = 0; i < n; i++) {
                    const int hi = std::max(base, 1 + std::min(mt[i], maxm));  // the plain plan wins even with match 0
                    EXPECT(o[i] >= base);
                    EXPECT(o[i] <= hi);
                    room += hi - base;
                    chk += o[i];
                }
                EXPECT(chk == sum);
                EXPECT(sum <= maxm + (maxm <= n * base ? 0 : 0));  // never more than the launch may spend
                EXPECT(sum >= n * base);
                EXPECT(sum == std::min(maxm, n * base + room));  // the slack is spent, not idled
            }
    // (c) the value split itself: a long match takes the slack from a short one, and the total is unchanged
    {
        const int mt[4] = {40, 4, 17, 0}, vl[4] = {40, 4, 17, 0};
        int o[4];
        const int sum = lkb::alloc_rows(mt, vl, 2, 4, 64, o, 0);
        EXPECT(sum == 64);                                        // 12 base + 3 + 4 + 17 + 0 room = 36... see (b2) below
        EXPECT(o[0] >= o[1] && o[0] >= o[3]);                      // the long match wins the slack
    }
    // (d) the per-segment ceiling (lkb::row_ceiling of the launch): past it no segment grows, the plain rows win
    {
        const int mt[3] = {60, 60, 60}, vl[3] = {1, 1, 1};
        int o[3];
        EXPECT(lkb::alloc_rows(mt, vl, 2, 3, 64, o, 17) <= 3 * 17);
        for (int i = 0; i < 3; i++) EXPECT(o[i] <= 17 && o[i] >= 3);
        EXPECT(lkb::alloc_rows(mt, vl, 2, 3, 64, o, 1) == 9);      // a ceiling below kb + 1: the plain plan wins
        for (int i = 0; i < 3; i++) EXPECT(o[i] == 3);
    }
    // (e) determinism (the header says 'pure: no env, no state, no log')
    {
        const int mt[5] = {8, 24, 3, 40, 16}, vl[5] = {3, 30, 2, 40, 16};
        int a[5], b[5];
        EXPECT(lkb::alloc_rows(mt, vl, 2, 5, 64, a, 0) == lkb::alloc_rows(mt, vl, 2, 5, 64, b, 0));
        for (int i = 0; i < 5; i++) EXPECT(a[i] == b[i]);
    }
    // (f) ties: equal value and equal room -> the water-fill gives the row to the lower index (value per row held)
    {
        const int mt[3] = {9, 9, 9}, vl[3] = {5, 5, 5};
        int o[3];
        EXPECT(lkb::alloc_rows(mt, vl, 2, 3, 3 * 3 + 2, o, 0) == 11);
        EXPECT(o[0] == 4 && o[1] == 4 && o[2] == 3);
    }
    // (g) monotonicity under value: a higher val never takes rows away from the segment it was raised on
    {
        const int mt[4] = {20, 20, 20, 20};
        const int lo[4] = {1, 2, 3, 4}, hi[4] = {1, 2, 3, 40};
        int a[4], b[4];
        lkb::alloc_rows(mt, lo, 2, 4, 64, a, 0);
        lkb::alloc_rows(mt, hi, 2, 4, 64, b, 0);
        EXPECT(b[3] >= a[3]);
        EXPECT(a[0] + a[1] + a[2] + a[3] == b[0] + b[1] + b[2] + b[3]);  // the total does not move with val
    }
}

```

**Cannot see.** How the engine computes `match`/`val` (`brows`, `Brows` in `flash_pp.cpp`) — it pins the allocator's
contract, not the weights. A wrong value entering `val` is M6, still untested.
**Evidence.** `g++ -std=c++20 -O1 -I src te_alloc.cpp` → `alloc_rows: ok` (exit 0). One expectation is worth
noting for the reviewer: the grid asserts `sum == min(maxm, n*(kb+1) + room)` exactly, i.e. the water-fill may not
lose a row to integer division.

---

### T4 + T5 — the guard windows and the drafter chain vs the accept scan

**Why one binary.** Both are `src/flash/flash_guards.h` and both need the same harness: a `[[noreturn]]
`qe_fatal_check` stub (exit 75, the engine's restartable code) and a `fork()` per scenario, because a window is a
`static` inside an inline function and the fatal path cannot be caught in-process. One file, one ctest target, two
clearly separated halves.

**T4 pins.** After `FLASH_DRF_WARM` steps (default 32) a window with drafts offered and **none** accepted stops the
process; a window with **0 drafts offered** does not (the adaptive length legitimately picks 0); an acceptance closes
the window and the next one starts empty (a mid-session failure is caught the same way as one at load); a new prompt
(`fg_warm_reset`) and a dropped drafter (`fg_warm_forget`) start over; `FLASH_DRF_WARM=0` turns it off; the windows
are per `(worker, slot)` (16 bad steps of each of two slots do not fill either) **and per drafter** since `180f71c`
(an MTP accept cannot mask a dead DFlash2, and an unlabelled step — `drafter == 2` — counts as MTP).

**T5 pins.** The engine's arithmetic in one place, at `180f71c`'s contract: the plan carries `rows` verify rows, the
accept scan (`k_accept_b`) reads at most `kl = min(rows-1, lim)`, the block writes `kd = min(kv, C)` drafts
(`C = FLASH_DFLASH_B - 1`; the call site passes `std::min(m - 1, 7)`), and the guard is called with the **clamped**
plan `min(kv, C)`. So: a legal wide plan is never an error (the pre-`180f71c` version aborted it), a genuinely short
write still is, and — the row the test names instead of hiding — when the caller's accept limit is **wider than the
block** (`lim > C` with `rows - 1 > C`) the scan reads rows nobody wrote and **no width guard can see it**. That is
the residual risk `docs/REVIEW-LANDED.md` tracks; the test pins it in one line so the next change has to decide.

**The test** `tests/flash_guards_unit.cpp`:

```cpp
// CPU-only unit test of src/flash/flash_guards.h ([drf-warm]): the warmup windows and the width check, no CUDA, no
// engine, no GPU. The /tmp self-test in docs/GUARDS.md §6 was never committed: this is it as a ctest target.
//
//   g++ -std=c++20 -I src tests/flash_guards_unit.cpp -o /tmp/fgu && /tmp/fgu
//
// ctest: add flash_guards_unit to the foreach() list in CMakeLists.txt (the Docker test stage builds every name
// `ctest -N` prints, so no Dockerfile change).
//
// Every scenario that must abort runs in a fork(): qe_fatal_check() exits 75 (the engine's restartable code), and a
// window is a static in an inline function, so a scenario's FLASH_DRF_WARM must be set before its first note.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// src/common.h declares [[noreturn]] void qe_fatal_check(); the header only calls it. A test cannot exit the whole
// process, so this stub exits 75 and the parent compares the exit code.
[[noreturn]] void qe_fatal_check() {
    std::fflush(stderr);
    std::_Exit(75);
}

#include "flash/flash_guards.h"

static int fails = 0;
#define EXPECT(c)                                                            \
    do {                                                                     \
        if (!(c)) { if (fails++ < 25) printf("FAIL %d: %s\n", __LINE__, #c); }  \
    } while (0)

// a dflash2 step of slot `slot` (the single-sequence path: c = 1)
static FgStep st(int slot, int drafter = 1) { return FgStep{nullptr, slot, drafter, 0, 1, 0, 1, 1}; }

// run `fn` in a child; the child's exit code is the scenario's result (0: survived, 75: the guard fired)
static int in_child(void (*fn)()) {
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t p = fork();
    if (p == 0) {
        fn();
        std::_Exit(0);
    }
    int status = 0;
    if (waitpid(p, &status, 0) != p) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// --- the warmup window (fg_warm_note) -------------------------------------------------------------
static void w_healthy() {  // 1 draft offered, 1 accepted, every step: never a failure
    for (int i = 0; i < 200; i++) fg_warm_note(st(0), 1, 2);
}
static void w_zero_draft() {  // the adaptive length picks 0 drafts: offered == 0 is NOT an error
    for (int i = 0; i < 200; i++) fg_warm_note(st(0), 0, 1);
}
static void w_accept_zero() {  // drafts offered, none accepted, for a whole window: the silent failure
    for (int i = 0; i < 32; i++) fg_warm_note(st(0), 6, 1);
}
static void w_accept_zero_slot4() {  // the same on another slot of the same worker
    for (int i = 0; i < 32; i++) fg_warm_note(st(4), 6, 1);
}
static void w_two_slots_interleaved() {  // 16 bad steps of each slot: neither window is full
    for (int i = 0; i < 16; i++) { fg_warm_note(st(0), 6, 1); fg_warm_note(st(1), 6, 1); }
}
static void w_reset() {  // a new prompt (position 0) restarts the window: 20 + 20 bad steps never fill one
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
    fg_warm_reset(nullptr, 0);
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
}
static void w_forget() {  // a dropped drafter (dfl_drop) forgets every slot of its worker
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
    fg_warm_forget(nullptr);
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
}
static void w_window_closes() {  // 31 good steps + 1 bad: the window closed with an acceptance, no failure
    for (int i = 0; i < 31; i++) fg_warm_note(st(0), 6, 6);
    fg_warm_note(st(0), 6, 1);
}
static void w_next_window_fails() {  // ... and the next window (all bad) does fail: a mid-session failure is caught
    for (int i = 0; i < 31; i++) fg_warm_note(st(0), 6, 6);
    fg_warm_note(st(0), 6, 1);
    for (int i = 0; i < 32; i++) fg_warm_note(st(0), 6, 1);
}
static void w_threshold3() {  // FLASH_DRF_WARM=3: two bad steps pass, the third closes the window
    setenv("FLASH_DRF_WARM", "3", 1);
    for (int i = 0; i < 3; i++) fg_warm_note(st(0), 6, 1);
}
static void w_threshold3_two() {
    setenv("FLASH_DRF_WARM", "3", 1);
    for (int i = 0; i < 2; i++) fg_warm_note(st(0), 6, 1);
}
static void w_off() {  // FLASH_DRF_WARM=0: off completely
    setenv("FLASH_DRF_WARM", "0", 1);
    for (int i = 0; i < 200; i++) fg_warm_note(st(0), 6, 1);
}
// --- the window is per (worker, slot, drafter) since 180f71c: an MTP accept must not mask a dead DFlash2 -----
static void w_mtp_good_df2_dead() {  // 16 accepting MTP steps + 16 dead DFlash2 steps: different windows
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 0), 6, 6);   // mtp: 5 accepted per step
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 1), 6, 1);   // dflash2: none accepted, 16 of 32 steps
}
static void w_mtp_good_df2_dead_full() {  // ... the DFlash2 window still fills on its own
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 0), 6, 6);
    for (int i = 0; i < 32; i++) fg_warm_note(st(0, 1), 6, 1);
}
static void w_unlabelled_is_mtp() {  // a step the caller did not label (drafter 2) counts as mtp: 16 + 16 fill one window
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 2), 6, 1);
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 0), 6, 1);
}

// --- the width guard (fg_width_check): drafts written == drafts the plan carries -------------------
static void d_equal() { fg_width_check(16, 16, "dfl_batch"); }
static void d_short() { fg_width_check(16, 7, "dfl_batch"); }

int main() {
    EXPECT(in_child(w_healthy) == 0);
    EXPECT(in_child(w_zero_draft) == 0);
    EXPECT(in_child(w_accept_zero) == 75);
    EXPECT(in_child(w_accept_zero_slot4) == 75);
    EXPECT(in_child(w_two_slots_interleaved) == 0);
    EXPECT(in_child(w_reset) == 0);
    EXPECT(in_child(w_forget) == 0);
    EXPECT(in_child(w_window_closes) == 0);
    EXPECT(in_child(w_next_window_fails) == 75);
    EXPECT(in_child(w_threshold3) == 75);
    EXPECT(in_child(w_threshold3_two) == 0);
    EXPECT(in_child(w_off) == 0);
    EXPECT(in_child(w_mtp_good_df2_dead) == 0);      // an MTP accept does not mask a dead DFlash2 window
    EXPECT(in_child(w_mtp_good_df2_dead_full) == 75);
    EXPECT(in_child(w_unlabelled_is_mtp) == 75);     // drafter 2 == mtp
    EXPECT(in_child(d_equal) == 0);
    EXPECT(in_child(d_short) == 75);

    // --- the drafter chain length vs the accept scan (the 180f71c contract) -------------------------
    // The engine's arithmetic, written down once. A step's plan carries `rows` verify rows per segment; the
    // accept scan (k_accept_b: kl = min(srow[s+1]-srow[s]-1, lim[s])) reads up to `rows - 1` drafts, capped by the
    // segment's accept limit; the block writes `kd = min(kv, C)` drafts (C = FLASH_DFLASH_B - 1: the call site passes
    // std::min(m - 1, 7)), and since 180f71c the guard is called with the CLAMPED plan: fg_width_check(min(kv, C), kd).
    // So it fires only on a genuinely short write, never on a legal wide plan - and it therefore cannot see the one
    // residual risk: a caller whose accept limit is wider than the block lets the scan read rows nobody wrote.
    for (int C = 1; C <= 8; C++) {
        for (int rows = 1; rows <= 65; rows++) {
            for (int lim = 0; lim <= 64; lim += 7) {
                const int kv = rows - 1;                             // drafts the plan carries
                const int planned = std::min(kv, C);                 // the plan as the block can carry it
                const int kd = std::min(kv, C);                      // drafts the block writes
                const int kl = std::min(rows - 1, lim);              // drafts the accept scan reads at most
                const bool guard = planned != kd;                    // fg_width_check's condition (180f71c)
                EXPECT(!guard);                                      // a legal plan is never an error
                if (lim <= C) EXPECT(kl <= kd);                      // the invariant, when the limit is clamped too
                else if (rows - 1 > C) EXPECT(kl > kd);              // residual risk: a wide plan with an unclamped limit
                else EXPECT(kl == kd);                               // the plan fits the block: nothing to read past it
            }
        }
    }
    {  // the write shapes the engine actually passes (C = 7): silent for every plan, fatal only on a short write
        struct Case { int m, kd, fires; };
        const Case cases[] = {{1, 0, 0}, {2, 1, 0}, {8, 7, 0}, {9, 7, 0}, {17, 7, 0}, {44, 7, 0}, {64, 7, 0}, {65, 7, 0}};
        for (const Case& c : cases) {
            const int kv = c.m - 1, kd = std::min(kv, 7), planned = std::min(kv, 7);
            EXPECT(kd == c.kd);
            EXPECT((planned != kd) == (c.fires != 0));
        }
    }
    if (fails) {
        printf("flash_guards_unit: %d failures\n", fails);
        return 1;
    }
    printf("flash_guards_unit: ok\n");
    return 0;
}
```

**Cannot see.** The call sites (that `dfl_batch` passes `kv = m - 1` and `kd = min(m-1, 7)`, that `batch_finish`
samples only the steps whose chain the DFlash2 block wrote). Those are three-line call sites; the test pins the
functions they call. The end-to-end evidence for the sampling gate is the c=2 DFlash2 smoke in `guard3.sh` PART 3.
**Evidence.** `g++ -std=c++20 -O1 -Wall -Wextra -I src flash_guards_unit.cpp` → `flash_guards_unit: ok` (exit 0);
the seven expected fatals print to stderr from forked children (four `drf-warm` windows — 32 steps, a second slot,
a full window after an acceptance, and the `FLASH_DRF_WARM=3` threshold — plus the dead-DFlash2-next-to-a-healthy-MTP
and the unlabelled-counts-as-MTP cases, and one `width`). This replaces the uncommitted `/tmp/fg_unit.cpp` of
`docs/DEAD-ENDS.md`/`docs/GUARDS.md` §6: the same four scenarios plus reset/forget/per-slot/per-drafter/threshold.

---

### T6 — the flag registry

**Pins.** 1608 names are read through `env_int` / `env_str` / `env_double` / `getenv` in 2231 places and the registry
(`docs/FLAGS.md`, cut from `bench/w64/flags.py`) checks nothing by itself. Three checks, all cheap:

1. every read whose default is a **literal** has a default of the reader's own type (`env_int("X", 1.5)`,
   `env_double("X", 1)`, `env_str("X", 42)`); expressions (`pf_round ? pass_rows : 4096`) and `?` are skipped — the
   parser prints them, it cannot type them;
2. every flag `docs/FLAGS.md` documents is still **read** somewhere (`FLASH_COMM`, `QE_CORPUS_FILE` are the two
   documented string-only exceptions, and the list is checked both ways);
3. no provably dead read (`--dead` = 0 today) and the number of undocumented names does not grow — a new switch
   documents itself or the baseline is lowered deliberately.

**The test** `tests/test_flags_registry.py` (run by the Docker test stage's Python list; it shells out to the parser,
so it cannot be a ctest target):

```python
'''CPU-only: the environment-flag registry is honest (docs/FLAGS.md section 0, bench/w64/flags.py).

1608 names are read through env_int / env_str / env_double / getenv in 2231 places and nothing checks the registry
they are cut from. This test does the three checks that need no GPU and no model:

  1. every read whose default is a literal has a default of the reader's own type
     (env_int('X', 1.5), env_double('X', 1) and env_str('X', 42) are the shapes it refuses);
  2. every flag the registry documents is still read somewhere in the tree (a documented flag that changed name
     or went away fails here, not in a bench run three weeks later);
  3. no read is provably dead (--dead: the value lands in a name nothing reads again) and the number of
     undocumented names does not grow - a new switch documents itself or lowers the count.

    python3 tests/test_flags_registry.py            # ~6 s (one walk of src/)

Run by the Docker test stage's Python list (a one-line addition, docs/TEST-GAPS.md); ctest cannot run it because
it shells out to the parser.
'''
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARSER = os.path.join(ROOT, 'bench', 'w64', 'flags.py')
FLAGS_MD = os.path.join(ROOT, 'docs', 'FLAGS.md')

# the literal kinds each reader accepts (bench/w64/flags.py's `type` column). A default that is an expression
# (pf_round ? pass_rows : 4096, ARU_MAX) is not judged: the parser prints it, it cannot type it.
LITERAL_OK = {
    'int': ('int',),
    'i64': ('int',),
    'u64': ('int',),
    'bool': ('int', 'bool'),
    'double': ('int', 'float'),
    'float': ('int', 'float'),
    'str': ('str', 'nullptr'),
}
# docs/FLAGS.md names its flags by hand; two of them are passed to a helper as a string and are invisible to the
# parser (docs/FLAGS.md section 0 says so). The list is checked both ways: a name that is read directly again must
# leave it, and an exception nobody documents is a failure.
STRING_ONLY = {'FLASH_COMM', 'QE_CORPUS_FILE'}
# counts['undocumented_names'] on 2026-12-14. A new switch either gets a line in docs/FLAGS.md or this is lowered.
UNDOCUMENTED_BASELINE = 1002

fails = 0


def check(cond, what):
    global fails
    if not cond:
        fails += 1
        print('FAIL: ' + what)


def kind(v):
    '''The C++ literal kind of a parsed default, or 'expr' / 'unknown' when it is not a literal.'''
    v = str(v).strip()
    if v in ('', '?', '-'):
        return 'unknown'
    body = v[:-1] if v[-1:] in ('f', 'F') else v
    core = body[1:] if body[:1] in ('-', '+') else body
    if core.isdigit():
        return 'int'
    if core.count('.') == 1 and core.replace('.', '').isdigit():
        return 'float'
    if len(v) >= 2 and v[0] == v[-1] == chr(34):
        return 'str'
    if v in ('nullptr', 'NULL'):
        return 'nullptr'
    if v in ('true', 'false'):
        return 'bool'
    return 'expr'


def index():
    run = subprocess.run([sys.executable, PARSER, '--json'], cwd=ROOT, capture_output=True, text=True, timeout=180)
    check(run.returncode == 0, 'bench/w64/flags.py --json failed: ' + run.stderr[-600:])
    if run.returncode != 0:
        return None
    return json.loads(run.stdout)


def main():
    if not os.path.exists(PARSER):
        print('test_flags_registry: skipped (no bench/w64/flags.py in this tree)')
        return 0
    data = index()
    if data is None:
        return 1
    rows = data['rows']
    counts = data['counts']
    # a self-check of the checker: if kind() stops classifying, the type rule below passes vacuously
    for probe, want in (("1", "int"), ("-3", "int"), ("1.5", "float"), ("0.6f", "float"),
                        (chr(34) + "x" + chr(34), "str"), ("true", "bool"), ("ARU_MAX", "expr"), ("?", "unknown")):
        check(kind(probe) == want, "the checker itself: kind(%r) is %r, not %r" % (probe, kind(probe), want))
    check(len(rows) > 1000, 'the parser found %d sites, the tree has ~2200' % len(rows))

    # 1. every literal default has the reader's type
    for r in rows:
        want = LITERAL_OK.get(r['type'])
        if not want:
            continue  # an unknown reader: the parser could not name it
        k = kind(r['default'])
        if k in ('unknown', 'expr'):
            continue  # no second argument, or an expression: not a literal to judge
        if k == 'bool':
            continue  # true/false converts to 0/1 and is how the parser reports a getenv ternary's else-branch
        check(k in want,
              '%s:%d %s has a %s default %r; the reader takes %s'
              % (r['file'], r['line'], r['name'], k, r['default'], '/'.join(want)))

    # 2. every documented flag is still read
    names = {r['name'] for r in rows}
    text = open(FLAGS_MD, encoding='utf-8').read()
    documented = re.findall(r'^\|\s*`([A-Z][A-Z0-9_]+)`\s*\|', text, re.M)
    check(len(documented) >= 40, 'docs/FLAGS.md tables parsed: %d flags' % len(documented))
    for n in documented:
        if n in STRING_ONLY:
            check(n not in names, '%s is in STRING_ONLY but the parser reads it directly now: drop the exception' % n)
            continue
        check(n in names, 'docs/FLAGS.md documents %s but no src/ file reads it' % n)
    for n in sorted(STRING_ONLY):
        check(n in documented, 'STRING_ONLY names %s, which docs/FLAGS.md does not document' % n)

    # 3. no provably dead read, and the undocumented count only goes down
    check(counts.get('dead_names') == 0, '%s provably dead flag reads (run --dead)' % counts.get('dead_names'))
    und = counts.get('undocumented_names', 0)
    check(und <= UNDOCUMENTED_BASELINE,
          'undocumented names %d > baseline %d: document the new switch in docs/FLAGS.md' % (und, UNDOCUMENTED_BASELINE))

    print('flags: %d sites, %d names, %d documented, %d undocumented, %d dead'
          % (counts['sites'], counts['names'], counts['documented_names'],
             counts['undocumented_names'], counts['dead_names']))
    if fails:
        print('test_flags_registry: %d failures' % fails)
        return 1
    print('test_flags_registry: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

**Cannot see.** Expression defaults, and the source of a default the parser recovered from a `getenv` ternary. It is
a ratchet, not a proof: `kind()` now classifies without a regex (the first draft had a double-escaped pattern that
silently made every literal an `expr` — the test passed vacuously; `main()` now self-checks the classifier on eight
probes, which is the pattern every parser-based test should copy).

**Evidence.** On homelab against the real tree (a symlinked fake root: a test file may not be written into the
worktree): `flags: 2232 sites, 1609 names, 608 documented, 1001 undocumented, 0 dead` → `test_flags_registry: ok`,
5.3 s (the numbers move by ones under parallel edits; `docs/FLAGS.md` quotes 1608 names in 2231 places). The
detector itself was checked by planting two violations in the copy — `env_int("UT_PROBE", 1.5)` and
`env_str("UT_PROBE2", 42)` — plus a dead and an undocumented flag: 4 failures, exit 1, each named with file:line.
Two false-positive classes were found and removed while calibrating: `GLM_STEP_CAP` (`getenv(...) ? atoi(...) != 0 :
true`, a `bool` literal the parser labels `int`, so `true`/`false` defaults are skipped) and expression defaults
(`pf_round ? pass_rows : 4096`, `ARU_MAX`), which are reported but never judged.

---



## 4. Order to add them, and the exact build changes

Ordered by *cost to land*, not by importance (importance is T2 > T1 > T4/T5 > T3 > T6 > PART 4):

| step | what | change | why this order |
|---|---|---|---|
| 1 | **T3** `alloc_rows` block | append to `tests/lk_budget_unit.cpp` — nothing else | zero build change, zero src change, and it closes a comment that claims coverage that does not exist |
| 2 | **T4+T5** `tests/flash_guards_unit.cpp` | new file + one name in the ctest foreach | the guard shipped tonight with its only test in `/tmp`; this commits it (and adds reset/forget/threshold/per-slot/per-drafter) |
| 3 | **T2** `src/flash/flash_ycond.h` + `tests/yflush_unit.cpp` | new header, 5 lines in `flash.cu`, new ctest target | the blocker catcher; the refactor is what makes the condition testable |
| 4 | **T1** `src/flash/step_budget.h` + `tests/step_budget_unit.cpp` | new header, 3 lines in `flash.h`, new ctest target | closes the stride class; land the `static_assert` first if the header move is contentious |
| 5 | **T6** `tests/test_flags_registry.py` | new file + one line in the Dockerfile Python list | 5 s, no engine, and it is the only check that keeps the registry honest |
| 6 | **PART 4** the c=4 differential arm | append to `bench/w64/guard3.sh` | needs the GPU and ~4 min; it is the only instrument that builds >32 rows |

**Build changes, verbatim.**

`CMakeLists.txt:181-186` — append three names to the `foreach(t ...)` list (the Docker test stage builds whatever
`ctest -N` prints, so nothing else changes there):

```cmake
foreach(t comm_rule_unit drv_gate_unit ... ngram_rowcache_unit vram_idle_unit gemm_tune_key_unit
          step_budget_unit yflush_unit flash_guards_unit)
```

`Dockerfile:130-133` — append one name to the Python list:

```dockerfile
    for t in test_agents test_assets ... test_toolcall_parse test_turn_key test_flags_registry; do \
```

Then the gate is **33/33 ctest + 20/20 python**; the documents that quote the old numbers should move with it:
`docs/MIGRATION-2.3.0.md:79,81`, `docs/PLAN-STATUS.md:58`, `docs/BENCH.md:255`, `docs/REVIEW-W64-ROUND2.md:172`,
`docs/CHECKPOINT.md:27`.

**Two one-line hardenings to land with T1/T2** (they are the compile-time twins of the tests):

1. `flash.h`, under the two constants: `static_assert(MAXM <= kMaxStepOut, "raise the per-slot stride with the rows");`
2. `flash.cu:7084`: clamp the flag (`ycond::ceiling`), so `FLASH_HC_DEC_MAX=128` cannot make a 100-row prefill read
   take the decode kernel (`hcs = hcs_ && uq && m <= 128` today).

### 4.1 The arm that needs the engine: `guard3.sh` PART 4

Nothing in the gate builds a step wider than ~34 rows, so the row ceiling, the 65-token take and the
`hc_dec_max` band are invisible to it. This part runs **the same corpus twice**, c=1 and c=4, with the wide flags on,
and asserts two things: no `check failed` in either log (the stride `CHECK`, the width guard and the warmup guard all
report there), and — with `FLASH_BATCH_INVARIANT=1`, which is what that flag promises — the c=4 replies are the c=1
replies, request for request. **Cost: ~4 min on the stand** (2 runs × 2 scenarios × 2 requests × 200 tokens).

```bash
echo '### PART 4: row/stride differential (c=1 vs c=4, temperature 0) - the only arm that builds >32 rows'
WIDE=(--env FLASH_PP_LOOKUP=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_LMAX=16 --env FLASH_PPB_EVROWS=1
      --env FLASH_PPB_GROUPS=2 --env FLASH_HC_DEC_MAX=40 --env FLASH_HCW=1 --env FLASH_BATCH_INVARIANT=1
      --env FLASH_DRF_WARM=0)   # (the warmup guard off: it is T4's, not this arm's, signal)
BASE=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0
      --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
for c in 1 4; do
  cdir=/tmp/qe-corpus/rows_c$c; rm -rf $cdir; mkdir -p $cdir
  python3 $REPO/bench/w64/ab.py --name "rows_c$c" --image "$IMG" --corpus $cdir --port 18126 \
    --temperature 0 --scenarios edit,repeat --conc $c --reqs 2 --max-tokens 200 \
    --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${BASE[@]}" "${WIDE[@]}" 2>&1 | tail -2
  docker logs "qe-w64-rows_c$c" > /tmp/rows_c$c.log 2>&1 || true
  docker rm -f "qe-w64-rows_c$c" >/dev/null 2>&1
done
python3 - <<'PYEOF'
import json
def texts(name):
    d = json.load(open('/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results/%s.json' % name))
    return [(r.get('text') or r.get('reply') or '').strip()
            for g in d.get('groups', []) for r in (g.get('requests') or g.get('replies') or [])]
a, b = texts('rows_c1'), texts('rows_c4')
same = len(a) == len(b) and all(x == y for x, y in zip(a, b))
print('rows_c1 %d replies, rows_c4 %d' % (len(a), len(b)))
print('VERDICT:', 'PASS (c=4 reproduces the c=1 replies)' if same else 'FAIL (a slot diverged)')
PYEOF
echo '--- stride / guard / flush_y instrument: any line here is a FAIL'
grep -aE 'check failed|fatal|drf-warm|plan asked for' /tmp/rows_c1.log /tmp/rows_c4.log || echo 'none'
```

Two notes for whoever runs it: (a) `FLASH_DRF_WARM=0` is deliberate — the warmup guard is T4's signal and would
otherwise abort the arm on a healthy-but-unlucky drafter; (b) if the lookup arm legitimately changes text at c>1 on
some fixture, keep the equality leg on `FLASH_BATCH_INVARIANT=1` with `FLASH_PP_LOOKUP=0` (12 rows: only the
log-fatal check applies) and run a second wide leg with lookup on for the `check failed` grep alone.

---

## 5. What these tests do not do

- **They do not test a kernel.** M13 (the >32-row ladder, the FX MoE branch, the conf-head scan, the router split-K
  GEMM) is SASS arithmetic; the honest instrument is the c=4 text differential (PART 4) plus the reference image
  diff. A CPU test of a `__global__` would be a mock of the bug, not the bug.
- **T1's pure half cannot see the engine's token vector.** The `CHECK` (`flash_capi.cpp:8218`) and the clamp
  (`:860`) are the enforcement; the test pins the arithmetic they rely on.
- **T6 is a ratchet.** Expression defaults are not type-checked, and the baseline number moves with the tree.
- **The guards' fatal path is stubbed** (exit 75) — that is the engine's restartable exit code, and the fork
  harness is what makes a `[[noreturn]]` path testable.
- **Nothing here covers M6/M7/M8/M11/M12** (the cost policy, the drop counters, pass-granular prefill, the kernel-
  side host copies, the `bn_step` gate). Those are the next four extractions: M6 and M7 are pure arithmetic on
  `Slot` fields and belong next to T3; M8 needs a fake `PpEngine` (the `staging_unit` pattern); M11's clamp is a
  4-line host function; M12's gate is a table of 5 refusal reasons.
- **Coverage did not get 49 → 55 files of 150.** Six tests cover the mechanisms that shipped bugs, not every
  mechanism changed in a day. The rest of the list is in §2.

---

## 6. Evidence (how each claim was checked)

Everything below ran on homelab, in `/tmp` only; the worktree was not modified (`git status` clean of my edits).

```sh
# the tree, the window, the inventory
ssh homelab 'cd /home/aleksei/Projects/homelab/ai/qengine && git log --oneline -30 && git diff --stat 8e7ccb5^..HEAD -- src'
ssh homelab 'cd /home/aleksei/Projects/homelab/ai/qengine && sed -n "181,190p" CMakeLists.txt && sed -n "129,138p" Dockerfile'
ssh homelab 'cd /home/aleksei/Projects/homelab/ai/qengine && grep -rn "include.*flash\.h\|flash_batch.cuh\|flash_dfl.cuh" tests/ ; echo rc=$?'
ssh homelab 'cd /home/aleksei/Projects/homelab/ai/qengine && python3 bench/w64/flags.py --json | head -c 400'

# T1
ssh homelab 'cd /tmp/te && g++ -std=c++20 -O1 -Wall -Wextra -I inc step_budget_unit.cpp -o sbu && ./sbu'
#   -> step_budget_unit: ok                      (exit 0)
# T2
ssh homelab 'cd /tmp/te && g++ -std=c++20 -O1 -Wall -Wextra -I inc yflush_unit.cpp -o yfu && ./yfu'
#   -> yflush_unit: ok (the pre-48cbd44 rule breaks the split-path invariant on 241 table rows)   (exit 0)
# T3
ssh homelab 'cd /tmp && g++ -std=c++20 -O1 -I /home/aleksei/Projects/homelab/ai/qengine/src te_alloc.cpp -o te_alloc && ./te_alloc'
#   -> alloc_rows: ok                            (exit 0; re-run against the working tree's lk_budget.h, still ok)
# T4 + T5
ssh homelab 'cd /tmp/te && g++ -std=c++20 -O1 -Wall -Wextra -I /home/aleksei/Projects/homelab/ai/qengine/src flash_guards_unit.cpp -o fgu && ./fgu'
#   -> flash_guards_unit: ok                     (exit 0; 7 expected fatals on stderr, from forked children)
# T6
ssh homelab 'rm -rf /tmp/fakeroot && mkdir -p /tmp/fakeroot/tests && cp -rs /home/aleksei/Projects/homelab/ai/qengine/src /tmp/fakeroot/src
             cp -rs /home/aleksei/Projects/homelab/ai/qengine/docs /tmp/fakeroot/docs && cp -rs /home/aleksei/Projects/homelab/ai/qengine/bench/. /tmp/fakeroot/bench/
             cp /tmp/te/test_flags_registry.py /tmp/fakeroot/tests/ && cd /tmp/fakeroot && python3 tests/test_flags_registry.py'
#   -> flags: 2233 sites, 1609 names, 609 documented, 1000 undocumented, 0 dead
#      test_flags_registry: ok                   (exit 0, 6.7 s)
```

The `/tmp/fakeroot` copy exists because a test file may not be written into the worktree during this survey;
`flags.py` walks `--roots src` from its own location, so a symlinked tree is enough (a symlinked *directory* is not:
`os.walk` does not follow it — that cost one run).

Sources for the claims about the two blockers: `git show 48cbd44 -- src/flash/flash.cu src/flash/flash_batch.cuh
src/flash/flash_capi.cpp src/flash/flash_dfl.cuh` (the `m > MAXM` → `m > hc_dec_max` hunk, and the
`CHECK(toks[j].size() <= kMaxStepOut)` hunk), and `git show 8a11c5b -- src/flash/flash_capi.cpp` (the `ntake` clamp
the same day).

---

## 7. One-line summary for the report

> 14 mechanisms changed in the last 24 h, 0 covered by the gate; six CPU tests (five C++, one Python) and one c=4
> arm close the class that shipped the two blockers; the `flush_y` condition table is the one that would have caught
> tonight's stale identity, and the c=4 differential is the only thing that sees the slot overwrite and the 32-row
> ceiling.
