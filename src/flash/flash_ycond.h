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
