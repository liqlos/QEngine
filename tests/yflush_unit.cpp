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
