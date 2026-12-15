# GUARDS: warmup / width guards for silent drafters

`src/flash/flash_guards.h` (new, standalone, checked) + `docs/GUARDS.patch` (the complete, apply-tested diff).
Status: the lead applied two pieces by hand — `#include "flash_guards.h"` at **global scope** in `flash.cu:83`
(before `namespace flash {`, so `flash_dfl.cuh` needs no include) and the `fg_warm_note` call in `Worker::dfl_account`
(line ~1755, after `const int md = lm.first;`) — and the tree compiles green. `docs/GUARDS.patch` holds only the
**remaining four pieces** (the three window resets, `fg_warm_forget`, `fg_width_check`, the `batch_finish` sample),
rebased on the current tree:

```sh
cd /home/aleksei/Projects/homelab/ai/qengine && patch -p1 --dry-run < docs/GUARDS.patch   # 5 hunks in flash_dfl.cuh, 1 in flash_batch.cuh
cd /home/aleksei/Projects/homelab/ai/qengine && patch -p1 < docs/GUARDS.patch             # then recompile; no other file changes
```

Targets exactly `flash_dfl.cuh` md5 `8c9d9a622dc3059fd90bf990f27dfe92` + `flash_batch.cuh` md5
`9ff63fd6d851c9a425e15346fec0f49e`; result `flash_dfl.cuh` md5 `3041f086a94f105ff761f590ff9aaf1f` +
`flash_batch.cuh` md5 `cd870fe3622b1a9f42b52e37e74d13ff` (validated with `patch --dry-run` on a fresh copy of the
worktree, and the patched tree compiles — §6).
The code blocks below are the same change, human-readable; line numbers drift.

Коротко по-русски: два стража из `docs/PLAN-STATUS.md` §7.1 (строки про vLLM #71719 и SGLang #34189).
`fg_warm_note` — окно на слот: после `FLASH_DRF_WARM` шагов (по умолчанию 32, `0` = выкл), если черновики
предлагались, а не принят ни один, процесс падает с именем драфтера, режимом (pp стадии, c) и подсказкой;
`fg_width_check` — записано столько черновиков, сколько просит план (иначе — разница и падение).

## 0. Why

Both are documented upstream failure classes (`docs/DEAD-ENDS.md`) that we reproduced ourselves:

| # | evidence | what we saw | guard |
|---|---|---|---|
| 1 | vLLM #71719, 2026-12-12: a draft-only / MTP checkpoint under pipeline parallelism starts **without an error** with a near-zero accept rate | `FLASH_DFLASH_PP=1`: 0.3 % acceptance on the second request, nothing complained (`docs/WIDE64.md` §8.1) | `fg_warm_note`: after N steps with drafts offered and none accepted -> hard error naming the drafter, the step count, the mode (pp stages / c) and the hint |
| 2 | SGLang #34189, 2026-08-09: more draft tokens than expected "under-write the ring", a later read takes stale slots, silently | not hit yet (the PP plan can ask for more rows than the block writes: 16/32-row plans, `FLASH_DFLASH_B=8`) | `fg_width_check`: drafts written == drafts the step's plan carries, the difference in the message |

Both are silent when they pass: a healthy drafter never reaches the failure path, and `FLASH_DRF_WARM=0` turns
guard 1 off completely.

## 1. The header

`src/flash/flash_guards.h`: inline functions + the counters (one window per `(worker, slot)`), no CUDA, no Worker /
`Dfl` members, so it collides with nothing. API:

```c
struct FgStep { const void* worker; int slot; int drafter;   // 0 mtp, 1 dflash2, 2 mtp/dflash2 (batched, unlabeled)
                int rank; int cards; int stage; int stages; int c; };
void fg_warm_note(const FgStep& s, int offered, int emitted);  // one drafter-managed step
void fg_warm_reset(const void* worker, int slot);              // a new prompt on the slot (position 0)
void fg_warm_forget(const void* worker);                       // the drafter was dropped (dfl_drop)
void fg_width_check(int planned, int written, const char* where);
```

`offered` = the drafts the step verified (`dfl_lkv_` on the single path; `bn_kd[i]` / `rows - 1` on the batched one),
`emitted` = the step's tokens (1 + accepted drafts). The window closes after `FLASH_DRF_WARM` steps; it fails only
when `offered > 0 && acc == 0` — a window with 0 drafts offered is **not** an error (the adaptive length may
legitimately pick 0 drafts and the rate picker then leaves the drafter by itself). A window that saw an acceptance
closes and the next one starts empty, so a failure that begins mid-session is caught like one at load.

The fatal path is the engine's `::qe_fatal_check()` (`src/common.h`): the same log drain / peers' abort word / exit
as `CHECK`. The header does **not** declare it: `flash_dfl.cuh` is included *inside* `namespace flash`
(`flash.cu:83 .. 13293`), so a declaration here would land in that namespace and miss the engine's symbol (a global
`qe_fatal_check` is declared by `common.h`, which the engine includes first). For the same reason the header opens no
namespace and prefixes every name with `fg_`: included from `flash_dfl.cuh` its inline functions live in
`namespace flash`, and the call sites (also in `flash`) see them by ordinary lookup.

**Include order** (why the include inside `namespace flash` is safe in the engine): the header's `#include <map>`,
`<mutex>`, `<algorithm>`, `<functional>`, `<cstdio>` and `"../env.h"` are already-included no-ops there — `flash.h`
(`flash.cu:8`, global scope) pulls all of them, `flash.cu:3` pulls `env.h`. If a future refactor moves those, either
include the header at global scope in `flash.cu` before `namespace flash {` (line 83; then it is fully
self-contained), or keep those includes above it.

## 2. Wiring, step 1: the include (APPLIED, global scope)

`flash.cu`, at **global scope**, just before `namespace flash {` (`flash.cu:83`) — the variant that needs no
include-order care (§1):

```c
#include "flash_guards.h"  // [drf-warm] docs/GUARDS.md: drafter warmup / width guards (FLASH_DRF_WARM)

namespace flash {
```

At global scope the header's inline functions are `::fg_warm_note` etc., and both call sites still see them: the
single-path site is inside `namespace flash` (an enclosing namespace), and `flash_batch.cuh` is a set of out-of-line
`flash::Worker` member definitions at global scope (a member body looks in its class's namespace *and* the global one).
The alternative — the include after `#pragma once` in `flash_dfl.cuh` — also works, but then every `<...>` header the
guard header uses (`<map>`, `<mutex>`, `<algorithm>`, `<functional>`, `<cstdio>`) and `env.h` must be included at
global scope *before* it (`flash.h` / `flash.cu:3` do that today).

## 3. Wiring, step 2: the call sites

### 3.1 The single-sequence path: the warmup window (`Worker::dfl_account`, ~1721)

Where the DFlash telemetry is counted (`dfl_steps_` / `dfl_toks_`), after the sample becomes attributable to a
drafter (the drafts' producer is the mode that verified them):

```c
    // (its ring pass covered the accepted rows; review L9: the live ring is this slot's, spec_launch bound it)
    if (lm.first == 1 && dfl_slot_ == cur_slot_) dfl_->ctx_pos = spos_;
    if (lm.first != lm.second) return;
    const int md = lm.first;
+   // [drf-warm] FLASH_DRF_WARM: the step's drafts (dfl_lkv_) and tokens (1 + accepted) into the slot's window
+   fg_warm_note({this, cur_slot_, md, p_.rank, p_.ngpu, p_.stage, p_.nstage, 1}, dfl_lkv_, n);
    if (dfl_->ad.on) { dfl_account_rate(s, md, n); return; }
```

**APPLIED** by the lead. It must come *after* `const int md = lm.first;` — a first attempt that put the call before
that declaration failed with `error: identifier "md" is undefined`.

`dfl_lkv_` is the number of drafts this step verified (set by `spec_launch`), `n` the step's emitted tokens. `c` is 1:
that path serves one sequence at a time. The call sits after the `lm.first != lm.second` return on purpose — a step
that verified the other drafter's drafts is not a sample of this drafter.

### 3.2 The batched path (PP=1, PP=2, PP≥3 and C>1): the same window in `Worker::batch_finish`

The one host site every batched step passes through — after its stream sync, on the last stage, per segment. This is
what covers the arm we actually lost (`FLASH_DFLASH_PP=1`): the step runs inside a captured graph, but `batch_finish`
still runs on the host after each launch, and `bem_h_[0]` holds the step's emitted count (`k_accept_b`).
`bsrow_h_` holds the segment's row starts; `dfl_->bn_kd[i]` (the owner's per-segment chain length,
`min(rows - 1, lim)`) is the drafts the C>1 arm wrote.

`flash_batch.cuh`, `Worker::batch_finish` (~1201, loop at 1234):

```c
    if (!p_.last()) return;  // pipeline stage before the last: no tokens here (the state comes from spec_state_set)
    for (int i = 0; i < bnseg_; i++) {
        const int* e = bem_h_ + i * (MAXM + 2);
+       // [drf-warm] docs/GUARDS.md: the batched step's drafter acceptance, per segment (PP=1/2/3 and C>1 alike);
+       // e[0] = emitted tokens (1 + accepted), offered = the drafts the step's chain wrote / its plan carries.
+       if (dfl_) {
+           const int rows = bsrow_h_[i + 1] - bsrow_h_[i];
+           const int off = dfl_->bn_step ? dfl_->bn_kd[i] : rows - 1;
+           fg_warm_note({this, bslots_[i], dfl_->bn_step ? 1 : 2, p_.rank, p_.ngpu, p_.stage, p_.nstage, bnseg_}, off, e[0]);
+       }
        blk_got_[i] = blk_ && batch_rps() > 1 ? e[MAXM + 1] : 0;
```

`dfl_` is the last stage's drafter (the loop is under `if (!p_.last()) return;`). The gate samples **only** steps whose
chain the DFlash2 block wrote: the C>1 arm (`bn_step`) or the PP arm (`FLASH_DFLASH_PP != 0` with one segment) — with
lookup on (`FLASH_BATCH_LOOKUP`, which is independent of the drafter) or with an MTP chain the drafts are somebody
else's and must not count against this drafter; the single path still covers MTP steps itself (`dfl_account`, md = 0).
The label is therefore `1` (dflash2). `bnseg_` is the step's concurrency (`c`), `bslots_[i]` its slots.

The name resolves even though `flash_batch.cuh` is included at global scope (`flash.cu:13297`) and the header (via
`flash_dfl.cuh`) inside `namespace flash`: a name in the body of an out-of-line member function is looked up in the
class's namespace too — `/tmp/fg_tu_mem.cpp` in §6 compiles exactly that context.

(Alternative if `batch_finish` must stay untouched: the PP=2 arm alone can also be sampled inside the non-`bn_step`
`dfl_batch`, at the end, from `bem_h_[0]` — that was the first design; `batch_finish` is strictly better because it
also covers PP=1 and C>1.)

### 3.3 The window resets (new conversation / dropped drafter)

`Worker::dfl_prefill_end` (~1341), where the drafter choice is already reset for a new prompt:

```c
    dfl_->ctx_pos = pos + n;
-   if (pos == 0) dfl_sel_.erase(cur_slot_);  // a new conversation: the drafter choice starts over
+   if (pos == 0) {  // a new conversation: the drafter choice and its warmup window start over
+       dfl_sel_.erase(cur_slot_);
+       fg_warm_reset(this, cur_slot_);
+   }
    const int rows = std::min(n, dfl_->tapcap);
```

`Worker::dfl_ext_end` (~2000; the D3 / pipeline-prefill hand-over of a prompt that starts at 0):

```c
    Dfl& d = *dfl_;
-   if (t0 == 0) dfl_sel_.erase(cur_slot_);  // a new conversation: the drafter choice starts over
+   if (t0 == 0) {  // a new conversation: the drafter choice and its warmup window start over
+       dfl_sel_.erase(cur_slot_);
+       fg_warm_reset(this, cur_slot_);
+   }
    const int lo = t1 - d.tapcap, p0 = std::max(t0, lo), rows = t1 - p0;
```

`Worker::dfl_multi_end` (~2131, multi-prompt prefill, same rule):

```c
        d.ctx_pos = sg[j].pos + sg[j].n;
-       if (sg[j].pos == 0) dfl_sel_.erase(sg[j].slot);
+       if (sg[j].pos == 0) {
+           dfl_sel_.erase(sg[j].slot);
+           fg_warm_reset(this, sg[j].slot);  // [drf-warm] a new prompt: the acceptance window starts over
+       }
        CUDA_CHECK(cudaStreamSynchronize(st_));  // (p0 is on the stack)
```

`Worker::dfl_drop` (~2157, optional: keeps the table small when a drafter is dropped and reloaded):

```c
    delete dfl_;
+   fg_warm_forget(this);  // [drf-warm] the windows of the dropped drafter
    dfl_ = nullptr;
```

### 3.4 The width guard: drafts written == drafts the plan carries (`Worker::dfl_batch`, ~1520)

Head of `dfl_batch`, non-`bn_step` branch (the PP path, `FLASH_DFLASH_BATCH=0`). `kv` = `m - 1` = the draft rows the
step's plan carries and exactly what the accept path reads (`k_accept_b`: `srow[s + 1] - srow[s] - 1`, capped by
`lim`); `kd` = the drafts `k_dfl_next_b` writes:

```c
    if (nseg != 1) return;
    dfl_->crp = dfl_->ringd;  // (the single-conversation path's ring; fixed per capture)
+   // [drf-warm] docs/DEAD-ENDS.md item 2: a short write leaves plan rows reading the previous step's chain tokens
+   fg_width_check(kv, kd, "dfl_batch");
    // [w64-dflpp] the step's positions are the batched rows' own (rpos_: row base from k_bmeta) and the block is
```

The write's call site is `flash_batch.cuh:815/816`: `dfl_batch(m - 1, std::min(m - 1, 7), nseg, bseg_d_,
bslots_[0])` — so `kd == kv` exactly when the plan is at most `FLASH_DFLASH_B - 1` rows wide; a wider plan (16 /
32-row lookup plans) aborts instead of silently verifying stale chain rows. If a caller ever passes fewer drafts on
purpose, the check is the place to say so.

Single path (`dfl_next`): no width guard needed — `k_next` writes exactly `kd` drafts and the next launch verifies
`min(dfl_kv_, k)` with `dfl_kv_ = kd`, so the accept path can never read past the write.

### 3.5 The `[dfl-batch]` C > 1 path (`FLASH_DFLASH_BATCH=1`): already enforced by its owner

`dflash2-batched`'s version refuses a plan wider than the block in the gate (`batch_launch` refuses `k + 1 >
dfq::BLK`), so the chain is `flk == min(rows - 1, lim)` with no block clamp on top, and `dfl_batch` CHECKs
`nr >= 2 && nr <= dfq::BLK && d.bn_n == nseg && nseg <= d.nslots && nseg * nr <= MAXM`. The host-side `lim` is not
kept, so `bn_kd[i]` IS that value by construction — a host `fg_width_check` there would be tautological. If that gate
is ever softened to clamp instead of refuse, the check is
`fg_width_check(std::min(bn_rows - 1, <lim>), written, "dfl_batch(bn)")` with the lim read back from the device (a
graph-safe trap in `k_dfl_plan`, `flash_dfl.cuh:1473`, is the alternative).

## 4. Coverage

| path | warmup guard | width guard |
|---|---|---|
| TP / single-sequence decode (`dfl_account`) | yes, 3.1 | n/a (see 3.4: no short write by construction) |
| PP=1 (in-graph) | **yes**, 3.2 (`batch_finish` runs on the host after each launch) | yes, 3.4 (the check runs at capture) |
| PP=2 | yes, 3.2 | yes, 3.4 |
| PP=3 | yes, 3.2 (no per-step timing change: `batch_finish` already syncs) | yes, 3.4 |
| C > 1 `[dfl-batch]` (`FLASH_DFLASH_BATCH=1`) | yes, 3.2 | owner's gate + CHECK (3.5) |
| lookup drafter | n/a (never on with this one: `alloc_state` turns `lk_on_` off); its counters are the `[lkstats]` line (`flash_capi.cpp:7973`) and `Slot::count_step` | n/a |

## 5. Switch and the failure output

`FLASH_DRF_WARM` (default 32, `0` = off; read once, like the drafter's other switches). Actual output of the
self-tests in §6:

```
check failed (flash_guards drf-warm) at src/flash/flash_guards.h:74: FLASH_DRF_WARM: the dflash2 drafter ran 32 steps
with 192 drafts offered and none accepted (mode: pp 1 stage(s) at stage 0, 1 card(s), c 1, rank 0). see
docs/DEAD-ENDS.md item 1: a drafter under PP starts silently with accept 0 - check the embedding owner and the state bank
```

```
check failed (flash_guards width) at src/flash/flash_guards.h:118: dfl_batch: the plan asked for 16 drafts, 7 written
(9 rows without a draft). see docs/DEAD-ENDS.md item 2: a plan wider than the write under-writes the state silently
```

(the width message's site label is the `where` argument, `dfl_batch` in 3.4).

## 6. Standalone checks (no CUDA, no engine) — run and passing

```sh
# 1) the header alone: global scope + the engine's inclusion context (inside namespace flash)
cd /home/aleksei/Projects/homelab/ai/qengine
g++ -std=c++17 -fsyntax-only -Wall -Wextra -Isrc -Isrc/flash /tmp/fg_tu_g.cpp /tmp/fg_tu_ns.cpp /tmp/fg_tu_mem.cpp
# -> no output, exit 0           (nvcc -std=c++17 -arch=sm_86 -Isrc -Isrc/flash -c /tmp/fg_tu_g.cpp: also exit 0)
```

**The wired tree** (patch applied to a scratch copy of `src/`, `patch -p1 < docs/GUARDS.patch`, then the
`flash.cu` TU with the project's flags):

```sh
# on homelab, scratch copy only (nothing in the worktree):
rm -rf /tmp/mig230-guardcheck && mkdir -p /tmp/mig230-guardcheck && cp -a /home/aleksei/Projects/homelab/ai/qengine/src /tmp/mig230-guardcheck/src
cd /tmp/mig230-guardcheck && patch -p1 < /tmp/guards.patch   # the copy of docs/GUARDS.patch
# -> patching file 'src/flash/flash_batch.cuh'; patching file 'src/flash/flash_dfl.cuh'
#    md5 after: flash_dfl.cuh 3041f086a94f105ff761f590ff9aaf1f, flash_batch.cuh cd870fe3622b1a9f42b52e37e74d13ff
nvcc -std=c++17 -arch=sm_86 -Isrc -Isrc/flash -DQE_Q35=1 --expt-relaxed-constexpr -c src/flash/flash.cu -o /tmp/flash_guardcheck4.o
# -> NVCC_EXIT=0, errors: 0, 13,523,736-byte object (--expt-relaxed-constexpr is the project's flag, CMakeLists:46:
#    the TU needs it for pre-existing ngram_row_bytes constexpr calls in flash_kernels.cuh, not for this patch)
```

`/tmp/fg_tu_g.cpp`:

```cpp
[[noreturn]] void qe_fatal_check();   // src/common.h in the engine; the header only calls it
#include "flash_guards.h"
void fg_tu_global() {
    fg_warm_note({nullptr, 0, 1, 0, 1, 0, 1, 1}, 1, 2);
    fg_warm_reset(nullptr, 0);
    fg_warm_forget(nullptr);
    fg_width_check(1, 1, "tu");
}
```

`/tmp/fg_tu_ns.cpp` (mirrors the engine: the std headers and `env.h` globally first, then the header inside
`namespace flash`):

```cpp
[[noreturn]] void qe_fatal_check();
#include <algorithm>  // the engine: flash.h (global scope) has already pulled every <...> the header uses
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include "env.h"      // the engine: flash.cu:3, before namespace flash opens
namespace flash {
#include "flash_guards.h"  // the engine: flash.cu:13293 includes flash_dfl.cuh here
void fg_tu_ns() {
    fg_warm_note({nullptr, 0, 0, 0, 1, 0, 1, 1}, 2, 1);
    fg_width_check(2, 2, "ns");
}
}  // namespace flash
```

`/tmp/fg_tu_mem.cpp` (the `batch_finish` context: the member is defined at global scope, as in `flash_batch.cuh`,
while the header was included inside `namespace flash`):

```cpp
[[noreturn]] void qe_fatal_check();
#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include "env.h"
namespace flash {
#include "flash_guards.h"  // the functions live in flash:: here
struct W { int x = 0; void f(int n); };
}  // namespace flash
void flash::W::f(int n) {  // exactly how Worker::batch_finish is defined (global scope, class in flash)
    fg_warm_note({this, 0, 1, 0, 1, 0, 1, 1}, 2, n);   // flash::fg_warm_note found by member lookup
    fg_width_check(n, n, "member");
}
```

```sh
# 2) runtime self-test: a stub qe_fatal_check() exits 75, then four scenarios
g++ -std=c++17 -O1 -Wall -Wextra -Isrc -Isrc/flash /tmp/fg_unit.cpp -o /tmp/fg_unit
/tmp/fg_unit ok            # -> "[fg-selftest] ok: healthy windows, a 0-draft window and equal width pass", exit 0
/tmp/fg_unit warm          # -> the drf-warm message of §5, exit 75
FLASH_DRF_WARM=0 /tmp/fg_unit warm   # -> "[fg-selftest] ok: FLASH_DRF_WARM=0, no failure", exit 0
/tmp/fg_unit width         # -> the width message of §5, exit 75
```

`/tmp/fg_unit.cpp` (the stub + the four cases):

```cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>
[[noreturn]] void qe_fatal_check() { std::fflush(stderr); std::exit(75); }  // the engine's restartable exit code
#include "flash_guards.h"
static FgStep fg_st(int drafter) { return FgStep{nullptr, 3, drafter, 0, 1, 0, 1, 1}; }
int main(int argc, char** argv) {
    const char* what = argc > 1 ? argv[1] : "ok";
    if (!std::strcmp(what, "ok")) {
        for (int i = 0; i < 40; i++) fg_warm_note(fg_st(1), 1, 2);  // 1 draft offered, 1 accepted each step
        for (int i = 0; i < 40; i++) fg_warm_note(fg_st(1), 0, 1);  // adaptive 0 drafts: offered == 0 is not an error
        fg_width_check(7, 7, "selftest");
        std::fprintf(stderr, "[fg-selftest] ok: healthy windows, a 0-draft window and equal width pass\n");
        return 0;
    }
    if (!std::strcmp(what, "warm")) {
        for (int i = 0; i < 32; i++) fg_warm_note(fg_st(1), 6, 1);
        const bool off = env_int("FLASH_DRF_WARM", 32) <= 0;
        std::fprintf(stderr, off ? "[fg-selftest] ok: FLASH_DRF_WARM=0, no failure\n" : "[fg-selftest] FAILED\n");
        return off ? 0 : 1;
    }
    if (!std::strcmp(what, "width")) { fg_width_check(16, 7, "selftest"); return 1; }
    return 2;
}
```

## 7. Where the existing counters are

* the guards' own window: `fg_warm_table()` in the header (per worker / slot). The engine's cumulative DFlash
  telemetry is `dfl_steps_[2]` / `dfl_toks_[2]` (`flash.h:2288`, printed by `flash_main.cpp:1689`): lifetime totals,
  they cannot see a failure that starts after the first replies — that is why the window is separate.
* per-slot request stats: `Slot::count_step` (`flash_capi.cpp:536`), `qe_draft_stats` (`flash_capi.cpp:8759`): steps,
  MTP drafted / accepted, lookup drafted / accepted.
* lookup drafter: `[lkstats]` `steps= / offered= / accepted= / accept_rate=` (`flash_capi.cpp:7973`), applied steps
  per PP (`ppb_lk`, `flash_capi.cpp:815-842`).
* the drafter step paths where the window is fed: `Worker::dfl_account` (`dfl_steps_[lm.first]++`, ~1721) on the
  single path, `Worker::batch_finish` (the `bem_h_` loop, ~1234) on the batched one.