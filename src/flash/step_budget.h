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
