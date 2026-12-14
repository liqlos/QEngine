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
