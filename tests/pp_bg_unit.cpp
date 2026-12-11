#include "../src/lk_budget.h"
#include <cstdio>
#include <vector>
#include <algorithm>

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

struct Slot {
    bool park = false, stop = false, inflight = true, bad = false, room_stop = false;
    int lim = 0, rem = -1, ahead = 4, room = 10000, pos = 100, rows = 0;
    std::vector<int> toks, steps;
};

int main() {
    const int k = 2, maxm = 32, maxp = 32, q = 4;
    long stops = 0, parks = 0;
    {
        Slot b;
        b.rows = 13; b.lim = 12;
        b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 12, false, false, k, maxm, maxp, 5, q, false, stops, parks);
        EXPECT(b.lim == k);
        EXPECT(b.rows == 13);
        EXPECT(b.pos == 103);
        EXPECT(!b.inflight);
        EXPECT(!b.stop && !b.park);
    }
    {
        Slot b;
        b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 12, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rows == 13);
        EXPECT(b.lim == 12);
        EXPECT(!b.stop);
    }
    {
        Slot b;
        b.toks = {1}; b.steps = {1};
        lkb::bg_after_step(b, 1, 0, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rows == 0);
        EXPECT(b.lim == k);
    }
    {
        Slot b;
        b.rem = 5; b.toks = {1, 2, 3}; b.steps = {3};
        lkb::bg_after_step(b, 3, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rem == 2);
        EXPECT(b.rows == 0 || b.lim <= b.rem - 1);
        EXPECT(!b.stop);
        lkb::bg_after_step(b, 2, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.rem == 0);
        EXPECT(b.stop);
    }
    {
        Slot b;
        b.room = 125; b.pos = 100; b.toks = {1, 2, 3}; b.steps = {3};
        const long s0 = stops;
        lkb::bg_after_step(b, 3, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.pos + (b.rows > 0 ? b.rows : k + 1) + 2 <= b.room + (b.stop ? 1000 : 0));
        EXPECT(stops >= s0);
    }
    {
        Slot b;
        b.ahead = 2; b.steps = {3, 3}; b.toks = {1, 2, 3, 4, 5, 6};
        const long p0 = parks;
        lkb::bg_after_step(b, 3, 0, false, false, k, maxm, maxp, 5, q, false, stops, parks);
        EXPECT(b.park && parks == p0 + 1);
    }
    {
        Slot b;
        b.ahead = 100; b.steps = {3}; b.toks.assign(62, 1);
        lkb::bg_after_step(b, 3, 16, false, false, k, maxm, maxp, 5, q, true, stops, parks);
        EXPECT(b.park);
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
    for (int rem = -1; rem <= 30; rem++)
        for (int room = 100; room <= 140; room += 4)
            for (int blk = 0; blk <= 32; blk += 4)
                for (int nrun = 1; nrun <= 8; nrun++)
                    for (int live = 0; live <= 1; live++) {
                        Slot b;
                        b.rem = rem; b.room = room; b.pos = 100; b.toks = {1, 2}; b.steps = {2};
                        lkb::bg_after_step(b, 2, blk, false, false, k, maxm, maxp, nrun, q, live != 0, stops, parks);
                        EXPECT(b.lim >= 0);
                        EXPECT(b.rows == 0 || b.rows - 1 <= b.lim || !live);
                        EXPECT(b.rows <= maxp);
                        if (live && b.rem > 0) EXPECT(b.lim <= b.rem - 1 || b.lim == k);
                    }
    for (int live = 0; live <= 1; live++)
        for (int blk = 0; blk <= 32; blk += 4)
            for (int rem = -1; rem <= 20; rem += 3) {
                Slot b;
                b.rem = rem; b.room = 100000; b.toks = {1}; b.steps = {1};
                lkb::bg_after_step(b, 2, blk, false, false, k, maxm, maxp, 3, q, live != 0, stops, parks);
                const int currows = std::max(std::min(b.rows > 0 ? b.rows : k + 1, std::min(maxp, b.lim + 1)), k + 1);
                if (live && b.rows > k + 1 && (rem < 0 || rem > b.rows)) EXPECT(currows == b.rows);
                if (!live) EXPECT(currows == k + 1);
                EXPECT(currows <= maxm);
            }
    for (int live = 0; live <= 1; live++) {
        const int ahead = 4, hostrows = 13;
        long longsteps = 0, steps = 0;
        Slot b;
        for (int call = 0; call < 50; call++) {
            b.rows = hostrows; b.lim = hostrows - 1; b.rem = -1; b.room = 1000000;
            b.toks.clear(); b.steps.clear();
            for (int st = 0; st < ahead; st++) {
                const int currows = std::max(std::min(b.rows > 0 ? b.rows : k + 1, std::min(maxp, b.lim + 1)), k + 1);
                steps++;
                if (currows > k + 1) longsteps++;
                b.toks.push_back(1); b.steps.push_back(3);
                lkb::bg_after_step(b, 3, 16, false, false, k, maxm, maxp, 3, q, live != 0, stops, parks);
            }
        }
        if (live) EXPECT(longsteps == steps);
        else EXPECT(longsteps * ahead == steps);
        printf("rows-live=%d: long-row steps %ld of %ld\n", live, longsteps, steps);
    }
    if (fails) return 1;
    printf("pp_bg_unit: ok\n");
    return 0;
}
