# GUARDS: warmup / width guards for silent drafters

`src/flash/flash_guards.h` (new, standalone) + the two call sites below. Status: **header written and checked;
NOT WIRED** — `flash_dfl.cuh` is being rewritten by `dflash2-batched` right now, so the include and the snippets are
applied later, in one patch, once that lands. Nothing else in the tree was touched.

Коротко по-русски: два стража из `docs/PLAN-STATUS.md` §7.1 (строки про vLLM #71719 и SGLang #34189).
`fg_warm_note` — окно на слот: после `FLASH_DRF_WARM` шагов (по умолчанию 32, `0` = выкл), если черновики
предлагались, а не принят ни один, процесс падает с именем драфтера, режимом (pp стадии, c) и подсказкой;
`fg_width_check` — записано столько черновиков, сколько просит план (иначе — разница и падение).

Tree state the snippets were cut from: `src/flash/flash_dfl.cuh` md5 `4debc754efd20fb6f60bbf6c0cbc10c4`, 2180
lines, 2026-12-14 03:19 (the `[dfl-batch]` per-slot-ring rewrite in progress). Line numbers drift — apply by context.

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
struct FgStep { const void* worker; int slot; int drafter;   // 0 mtp, 1 dflash2
                int rank; int cards; int stage; int stages; int c; };
void fg_warm_note(const FgStep& s, int offered, int emitted);  // one drafter-managed step
void fg_warm_reset(const void* worker, int slot);              // a new prompt on the slot (position 0)
void fg_warm_forget(const void* worker);                       // the drafter was dropped (dfl_drop)
void fg_width_check(int planned, int written, const char* where);
```

`offered` = the drafts the step verified (`dfl_lkv_` on the single path, `m - 1` on the batched one), `emitted` =
the step's tokens (1 + accepted drafts). The window closes after `FLASH_DRF_WARM` steps; it fails only when
`offered > 0 && acc == 0` — a window with 0 drafts offered is **not** an error (the adaptive length may legitimately
pick 0 drafts and the rate picker then leaves the drafter by itself). A window that saw an acceptance closes and the
next one starts empty, so a failure that begins mid-session is caught like one at load.

The fatal path is the engine's `::qe_fatal_check()` (`src/common.h`): same log drain / peers' abort word / exit as
`CHECK`. The header does **not** declare it: `flash_dfl.cuh` is included *inside* `namespace flash`
(`flash.cu:83 .. 13293`), so a declaration here would land in that namespace and miss the engine's symbol (a global
`qe_fatal_check` is declared by `common.h`, which the engine includes first). For the same reason the header opens no
namespace and prefixes every name with `fg_`: included from `flash_dfl.cuh` its inline functions simply live in
`namespace flash`, and the call sites (also in `flash`) see them.

**Include order** (why the include inside `namespace flash` is safe in the engine): the header's `#include <map>`,
`<mutex>`, `<algorithm>`, `<functional>`, `<cstdio>` and `"../env.h"` are already-included no-ops there — `flash.h`
(`flash.cu:8`, global scope) pulls all of them, `flash.cu:3` pulls `env.h`. If a future refactor moves those, either
include the header at global scope in `flash.cu` before `namespace flash {` (line 83; then it is fully
self-contained), or keep the includes above it.

## 2. Wiring, step 1: the include (one line)

`src/flash/flash_dfl.cuh`, right after `#pragma once` (`flash_dfl.cuh:11`):

```c
#pragma once
+#include "flash_guards.h"  // [drf-warm] docs/GUARDS.md: the drafter warmup / width guards (FLASH_DRF_WARM)
 
namespace dfq {
```

(Equivalent, and free of the include-order requirement of §1: the same line in `flash.cu` just before
`namespace flash {` at line 83.)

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

`dfl_lkv_` is the number of drafts this step verified (set by `spec_launch`), `n` the step's emitted tokens. `c` is
1: that path serves one sequence at a time. The guard is called after the `lm.first != lm.second` return on purpose —
a step that verified the other drafter's drafts is not a sample of this drafter.

### 3.2 The window resets (new conversation / dropped drafter)

`Worker::dfl_prefill_end` (`~1341`), where the drafter choice is already reset for a new prompt:

```c
    dfl_->ctx_pos = pos + n;
-   if (pos == 0) dfl_sel_.erase(cur_slot_);  // a new conversation: the drafter choice starts over
+   if (pos == 0) {  // a new conversation: the drafter choice and its warmup window start over
+       dfl_sel_.erase(cur_slot_);
+       fg_warm_reset(this, cur_slot_);
+   }
    const int rows = std::min(n, dfl_->tapcap);
```

`Worker::dfl_multi_end` (`~2131`, multi-prompt prefill, same rule):

```c
        d.ctx_pos = sg[j].pos + sg[j].n;
-       if (sg[j].pos == 0) dfl_sel_.erase(sg[j].slot);
+       if (sg[j].pos == 0) {
+           dfl_sel_.erase(sg[j].slot);
+           fg_warm_reset(this, sg[j].slot);  // [drf-warm] a new prompt: the acceptance window starts over
+       }
        CUDA_CHECK(cudaStreamSynchronize(st_));  // (p0 is on the stack)
```

`Worker::dfl_drop` (`~2157`, optional: keeps the table small when a drafter is dropped and reloaded):

```c
    delete dfl_;
+   fg_warm_forget(this);  // [drf-warm] the windows of the dropped drafter
    dfl_ = nullptr;
```

### 3.3 The batched PP path: same window, accepted count from `bem_h_` (`Worker::dfl_batch`, ~1520)

`FLASH_DFLASH_PP=2` calls `dfl_batch` **per step** from `flash_batch.cuh` after the caller's
`cudaStreamSynchronize` (`flash_batch.cuh:1033-1052`), so the step's emitted count is readable in the host-mapped
`bem_h_[0]` (`k_accept_b` writes it) and the same window covers the batched path. End of the non-`bn_step` branch:

```c
    k_dfl_next_b<<<1, 32, 0, st_>>>(svt_, otok_, bacc_, dfl_->tok + 1, kd, nseg, segs);
    KCHK("dfl batch");
+   // [drf-warm] FLASH_DFLASH_PP=2 runs this call per step, after the caller's sync, so bem_h_[0] holds this step's
+   // emitted count (k_accept_b); PP=1 captures the call into the graph (once, at capture) and PP=3 has not synced yet.
+   static const int fg_ppv = env_int("FLASH_DFLASH_PP", 0);
+   if (fg_ppv == 2 && bem_h_) fg_warm_note({this, slot, 1, p_.rank, p_.ngpu, p_.stage, p_.nstage, nseg}, kv, bem_h_[0]);
    // [w64-dflpp] FLASH_DFLASH_DEBUG=1: what the batched path feeds the drafter and what it drafts
```

`kv` (= `m - 1`) is the drafts the step's rows carry, `bem_h_[0]` its emitted tokens. `c` = `nseg` (1 by the
`nseg == 1` gate of this path).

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
32-row lookup plans) now aborts instead of silently verifying stale chain rows. If a caller ever passes fewer drafts
on purpose, the check is the place to say so.

Single path (`dfl_next`): no width guard needed — `k_next` writes exactly `kd` drafts and the next launch verifies
`min(dfl_kv_, k)` with `dfl_kv_ = kd`, so the accept path can never read past the write.

### 3.5 The `[dfl-batch]` C > 1 path (`FLASH_DFLASH_BATCH=1`, not applied here)

That path (owned by `dflash2-batched`) drafts on per-slot rings and already clamps the plan in `k_dfl_plan`
(`flash_dfl.cuh:1473`): `flk = min(rows - 1, min(lim, BLK - 1))`, and its comment says the gate refuses `k + 1 > BLK`
— i.e. the same invariant as 3.4, enforced by refusing the step. A host-side `fg_width_check` cannot see `lim`
(device-only), so if that gate is ever softened to clamp instead of refuse, the invariant needs a device-side trap in
`k_dfl_plan`. The accepted counts are available per step in `Worker::batch_finish` (`flash_batch.cuh`), after its
`cudaStreamSynchronize` and in the `bem_h_` loop (`flash_batch.cuh:1234`) — one line, for the day this path needs the
same warmup window:

```c
    for (int i = 0; i < bnseg_; i++) {
        const int* e = bem_h_ + i * (MAXM + 2);
+       // [drf-warm] docs/GUARDS.md: the C>1 batched drafter's acceptance, per segment
+       if (dfl_ && dfl_->bn_step) fg_warm_note({this, bslots_[i], 1, p_.rank, p_.ngpu, p_.stage, p_.nstage, bnseg_}, dfl_->bn_rows - 1, e[0]);
        blk_got_[i] = blk_ && batch_rps() > 1 ? e[MAXM + 1] : 0;
```

## 4. Coverage

| path | warmup guard | width guard |
|---|---|---|
| TP / single-sequence decode (`dfl_account`) | yes, 3.1 | n/a (see 3.4: no short write by construction) |
| PP=2 (`FLASH_DFLASH_PP=2`) | yes, 3.3 | yes, 3.4 |
| PP=1 (in-graph) | **no host hook** (the call runs once, at capture); add the sample where the step's host side runs — `flash_batch.cuh` `batch_finish`, 3.5's snippet with `!bn_step` | yes, 3.4 (the check runs at capture) |
| PP=3 | no (no sync before `dfl_batch`; the arm is documented broken: 31 % acceptance, `docs/WIDE64.md` §8.1) | yes, 3.4 |
| C > 1 `[dfl-batch]` | not applied, site in 3.5 | not applied; the owner's gate refuses wider plans (3.5) |
| lookup drafter | n/a (never on with this one: `alloc_state` turns `lk_on_` off); its counters are the `[lkstats]` line (`flash_capi.cpp:7973`) and `Slot::count_step` | n/a |

## 5. Switch and the failure output

`FLASH_DRF_WARM` (default 32, `0` = off; read once, like the drafter's other switches). Actual output of the
self-tests in §6:

```
check failed (flash_guards drf-warm) at src/flash/flash_guards.h:72: FLASH_DRF_WARM: the dflash2 drafter ran 32 steps
with 192 drafts offered and none accepted (mode: pp 1 stage(s) at stage 0, 1 card(s), c 1, rank 0). see
docs/DEAD-ENDS.md item 1: a drafter under PP starts silently with accept 0 - check the embedding owner and the state bank
```

```
check failed (flash_guards width) at src/flash/flash_guards.h:116: dfl_batch: the plan asked for 16 drafts, 7 written
(9 rows without a draft). see docs/DEAD-ENDS.md item 2: a plan wider than the write under-writes the state silently
```

(the `where` field of the width message is the call site's label, `dfl_batch` in 3.4).

## 6. Standalone checks (no CUDA, no engine) — run and passing

```sh
# 1) the header alone: global scope + the engine's inclusion context (inside namespace flash)
cd /data/qe-wt/mig230
g++ -std=c++17 -fsyntax-only -Wall -Wextra -Isrc -Isrc/flash /tmp/fg_tu_g.cpp /tmp/fg_tu_ns.cpp
# -> no output, exit 0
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
* the drafter step path where the window is fed: `Worker::dfl_account` (`dfl_steps_[lm.first]++`, `flash_dfl.cuh`
  ~`1721`) on the single path, `Worker::batch_finish` on the batched one.
