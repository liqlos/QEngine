// [drf-warm] src/flash/flash_guards.h -- warmup guards that turn two SILENT drafter failures into errors.
//
// Why (docs/DEAD-ENDS.md):
//   item 1 (vLLM #71719, 2026-12-12): a draft-only / MTP checkpoint under pipeline parallelism starts WITHOUT ERROR
//   with a near-zero accept rate; we hit the same class with FLASH_DFLASH_PP=1 (0.3 % on the second request, nothing
//   complained). fg_warm_note() counts a drafter's steps, the drafts it offered and the drafts accepted, per slot;
//   after FLASH_DRF_WARM steps (default 32, 0 = off) a window with drafts offered and none accepted stops the process
//   with the drafter, the mode and the hint instead of serving drafts nobody takes.
//   item 2 (SGLang #34189, 2026-08-09): more planned draft tokens than written "under-write" the state and a later
//   read takes stale slots, silently. fg_width_check() requires the drafts a step actually wrote to equal the drafts
//   its plan carries and reports the difference.
//
// How: inline functions + the counters they keep (a window per (worker, slot)); no Worker / Dfl members, no CUDA, so
// the header builds with a plain C++ compiler (docs/GUARDS.md has the standalone check).
//
// The fatal path is the engine's ::qe_fatal_check() (src/common.h: log drain, the peers' abort word, exit). It is
// NOT declared here: flash_dfl.cuh is included INSIDE namespace flash (flash.cu:83 .. 13293), so a declaration in this
// header would land in that namespace and miss the engine's symbol. In the engine common.h is included first and
// already declares it; the standalone syntax check declares it in its TU (docs/GUARDS.md). The header itself opens no
// namespace and prefixes everything with fg_ for the same reason: included from flash_dfl.cuh its inline functions
// live in namespace flash and the call sites see them by ordinary lookup.
#pragma once
#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>

#include "../env.h"  // env_int: no CUDA dependency (tests/env_unit.cpp builds it with a plain compiler)

// ---- the warmup window (docs/DEAD-ENDS.md item 1) ------------------------------------------------
struct FgWarm {
    long long steps = 0;    // drafter-managed steps of the slot whose drafts came from the mode that verified them
    long long offered = 0;  // the drafts those steps verified
    long long acc = 0;      // the drafts of them accepted (a step emits its pending token + the accepted drafts)
};
struct FgKey {
    const void* worker;  // &Worker: a process runs one worker per rank / pp stage, each keeps its own windows
    int slot;            // conversation slot
    int drafter = 0;     // 0 mtp, 1 dflash2: an accept of one must not mask a dead other (review LANDED risk 2)
    bool operator<(const FgKey& o) const {
        if (worker != o.worker) return std::less<const void*>()(worker, o.worker);
        if (slot != o.slot) return slot < o.slot;
        return drafter < o.drafter;
    }
};
inline std::map<FgKey, FgWarm>& fg_warm_table() {
    static std::map<FgKey, FgWarm> t;  // per process; the keys are workers / slots of the engine
    return t;
}
inline std::mutex& fg_warm_mu() {
    static std::mutex m;  // tp ranks / pp stages step on their own threads
    return m;
}

// one drafter-managed step: its identity, the drafts it verified and the tokens it emitted (1 + accepted)
struct FgStep {
    const void* worker;  // &Worker
    int slot;            // conversation slot
    int drafter;         // 0: mtp, 1: dflash2, 2: a batched step whose chain the caller did not label (either)
    int rank;            // p_.rank
    int cards;           // p_.ngpu
    int stage;           // p_.stage
    int stages;          // p_.nstage (pp stages)
    int c;               // segments of the step (the step's concurrency: 1 on the single-sequence path)
};
inline const char* fg_drafter_name(int md) {
    return md == 1 ? "dflash2" : md == 0 ? "mtp" : "mtp/dflash2";  // (0: the MTP chain, 1: the DFlash2 block)
}

inline bool fg_strict() {  // FLASH_DRF_WARM_STRICT=1: a failed drafter window aborts the process (default: warn only)
    static const bool v = [] { const char* e = getenv("FLASH_DRF_WARM_STRICT"); return e && atoi(e) != 0; }();
    return v;
}
[[noreturn]] inline void fg_warm_fail(const FgStep& s, long long steps, long long offered) {
    fprintf(stderr,
            "check failed (flash_guards drf-warm) at %s:%d: FLASH_DRF_WARM: the %s drafter ran %lld steps with %lld drafts "
            "offered and none accepted (mode: pp %d stage(s) at stage %d, %d card(s), c %d, rank %d). see docs/DEAD-ENDS.md "
            "item 1: a drafter under PP starts silently with accept 0 - check the embedding owner and the state bank\n",
            __FILE__, __LINE__, fg_drafter_name(s.drafter), steps, offered, s.stages, s.stage, s.cards, s.c, s.rank);
    // production default: WARN, do not kill a serving process on a heuristic; FLASH_DRF_WARM_STRICT=1 opts into the abort
    if (fg_strict()) ::qe_fatal_check();
}

// the step's window: after FLASH_DRF_WARM steps it closes. A window with drafts offered and none accepted is the
// silent failure; a window that saw an acceptance closes and the next one starts empty, so a failure that begins
// mid-session (the second request of the PP=1 run) is caught the same way as one at load. offered == 0 over a whole
// window is NOT an error: the adaptive length may legitimately pick 0 drafts, and the rate picker then leaves the
// drafter by itself.
inline void fg_warm_note(const FgStep& s, int offered, int emitted) {
    static const int kSteps = env_int("FLASH_DRF_WARM", 32);  // 0: off (read once, like the drafter's other switches)
    if (kSteps <= 0) return;
    std::lock_guard<std::mutex> lk(fg_warm_mu());
    FgWarm& w = fg_warm_table()[FgKey{s.worker, s.slot, s.drafter == 2 ? 0 : s.drafter}];  // an unlabelled step counts as mtp
    w.steps++;
    w.offered += std::max(0, offered);
    w.acc += std::max(0, emitted - 1);
    if (w.steps < kSteps) return;
    const long long steps = w.steps, offered_ = w.offered, acc = w.acc;
    w = FgWarm{};  // the window closes: the next one starts empty
    if (offered_ > 0 && acc == 0) fg_warm_fail(s, steps, offered_);
}

// a new prompt on a slot (position 0): its window starts over
inline void fg_warm_reset(const void* worker, int slot) {
    std::lock_guard<std::mutex> lk(fg_warm_mu());
    for (int d = 0; d < 2; d++) fg_warm_table().erase(FgKey{worker, slot, d});
}

// the drafter was dropped (Worker::dfl_drop): the windows of its worker go (a few bytes per worker / slot otherwise)
inline void fg_warm_forget(const void* worker) {
    std::lock_guard<std::mutex> lk(fg_warm_mu());
    auto& t = fg_warm_table();
    for (auto it = t.begin(); it != t.end();) {
        if (it->first.worker == worker) it = t.erase(it);
        else ++it;
    }
}

// ---- the width guard (docs/DEAD-ENDS.md item 2) --------------------------------------------------
[[noreturn]] inline void fg_width_fail(const char* where, int planned, int written) {
    fprintf(stderr,
            "check failed (flash_guards width) at %s:%d: %s: the plan asked for %d drafts, %d written (%d rows without a "
            "draft). see docs/DEAD-ENDS.md item 2: a plan wider than the write under-writes the state silently\n",
            __FILE__, __LINE__, where ? where : "?", planned, written, planned - written);
    // production default: WARN, do not kill a serving process on a heuristic; FLASH_DRF_WARM_STRICT=1 opts into the abort
    if (fg_strict()) ::qe_fatal_check();
}

// the drafts a step actually wrote must equal the drafts its plan carries (the number the accept path reads); a short
// write leaves plan rows reading the previous step's chain tokens with no error.
inline void fg_width_check(int planned, int written, const char* where) {
    if (planned == written) return;
    fg_width_fail(where, planned, written);
}
