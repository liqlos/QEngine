#include "../src/lk_budget.h"
#include <cstdio>
#include <vector>
#include <algorithm>

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

struct Slot {
    bool park = false, stop = false, inflight = true, bad = false, room_stop = false;
    int rem = -1, ahead = 4, room = 10000, pos = 100, rows = 0;
    std::vector<int> toks, steps;
};

int main() {
    const int k = 2, maxm = 32, maxp = 32, q = 4;
    long stops = 0, parks = 0;
    {
        auto r = lkb::seg_rows(13, -1, k, maxp);
        EXPECT(r.rows == 13 && r.lim == 12);
        r = lkb::seg_rows(0, -1, k, maxp);
        EXPECT(r.rows == k + 1 && r.lim == k);
        r = lkb::seg_rows(13, 5, k, maxp);
        EXPECT(r.rows == 5 && r.lim == 4);
        r = lkb::seg_rows(0, 2, k, maxp);
        EXPECT(r.rows == k + 1 && r.lim == 1);
        r = lkb::seg_rows(40, -1, k, maxp);
        EXPECT(r.rows == maxp && r.lim == maxp - 1);
    }
    {
        Slot b;
        b.rows = 13;
        b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 12, false, false, k, maxm, maxp, 5, q, false, stops, parks);
        EXPECT(b.rows == 13);
        EXPECT(b.pos == 103 && !b.inflight && !b.stop && !b.park);
    }
    {
        Slot b;
        b.rows = 13;
        b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 12, false, false, k, maxm, maxp, 5, q, false, stops, parks, false);
        EXPECT(b.rows == 0);
        Slot l;
        l.rows = 13;
        l.toks = {1, 2, 3}; l.steps = {3};
        lkb::bg_after_step(l, 3, 12, false, false, k, maxm, maxp, 5, q, true, stops, parks, false);
        EXPECT(l.rows == 5);  // [w64] live rows follow the fair share: cap(32, 5, 2) = 4
    }
    {
        Slot b;
        b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 12, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rows == 5 && !b.stop);  // [w64]
        Slot z;
        z.toks = {1}; z.steps = {1};
        lkb::bg_after_step(z, 1, 0, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(z.rows == 0);
    }
    {
        Slot b;
        b.rem = 5; b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rem == 2 && !b.stop);
        lkb::bg_after_step(b, 2, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rem == 0 && b.stop);
    }
    {
        Slot b;
        b.room = 125; b.pos = 100; b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.pos + (b.rows > 0 ? b.rows : k + 1) + 2 <= b.room || b.stop);
    }
    {
        Slot b;
        b.ahead = 2; b.steps = {3, 3}; b.toks = {1, 2, 3, 4, 5, 6};
        const long p0 = parks;
        lkb::bg_after_step(b, 3, 0, false, false, k, maxm, maxp, 5, q, false, stops, parks);
        EXPECT(b.park && parks == p0 + 1);
        Slot c;
        c.ahead = 100; c.steps = {3}; c.toks.assign(124, 1);  // [w64] the per-slot cap is 128 now
        lkb::bg_after_step(c, 3, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(c.park);
    }
    {
        Slot b;
        b.toks = {1}; b.steps = {1};
        lkb::bg_after_step(b, 1, 0, true, false, k, maxm, maxp, 5, q, false, stops, parks);
        EXPECT(b.stop && b.bad);
        Slot e;
        e.toks = {1}; e.steps = {1};
        lkb::bg_after_step(e, 1, 0, false, true, k, maxm, maxp, 5, q, false, stops, parks);
        EXPECT(e.stop && !e.bad);
    }
    for (int live = 0; live <= 1; live++) {
        const int ahead = 4, hostrows = 13;
        long longsteps = 0, steps = 0;
        Slot b;
        for (int call = 0; call < 50; call++) {
            b.rows = hostrows; b.rem = -1; b.room = 1000000;
            b.toks.clear(); b.steps.clear();
            for (int st = 0; st < ahead; st++) {
                const auto sr = lkb::seg_rows(b.rows, b.rem, k, maxp);
                steps++;
                if (sr.rows > k + 1) longsteps++;
                b.toks.push_back(1); b.steps.push_back(3);
                lkb::bg_after_step(b, 3, live ? 16 : 0, false, false, k, maxm, maxp, 3, q, live != 0, stops, parks);
            }
        }
        EXPECT(longsteps > 0);
        if (!live) EXPECT(longsteps == steps);
        printf("rows-live=%d: long-row steps %ld of %ld\n", live, longsteps, steps);
    }
    for (int rem = -1; rem <= 30; rem++)
        for (int room = 100; room <= 140; room += 4)
            for (int blk = 0; blk <= 32; blk += 4)
                for (int nrun = 1; nrun <= 8; nrun++)
                    for (int live = 0; live <= 1; live++) {
                        Slot b;
                        b.rem = rem; b.room = room; b.pos = 100; b.toks = {1, 2}; b.steps = {2};
                        lkb::bg_after_step(b, 2, blk, false, false, k, maxm, maxp, nrun, q, live != 0, stops, parks);
                        EXPECT(b.rows <= maxp);
                        const auto sr = lkb::seg_rows(b.rows, b.rem, k, maxp);
                        EXPECT(sr.rows >= k + 1 && sr.rows <= maxp && sr.lim <= sr.rows - 1);
                        if (b.rem > 0) EXPECT(sr.lim <= b.rem - 1);
                    }
    if (fails) return 1;
    printf("pp_bg_unit: ok\n");
    return 0;
}
