#include "lk_budget.h"
#include <cstdio>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

static int total(const std::vector<int>& v) { int t = 0; for (int x : v) t += x; return t; }

int main() {
    EXPECT(lkb::cap(32, 8, 2) == 10);
    EXPECT(lkb::cap(32, 4, 2) == 22);
    EXPECT(lkb::cap(32, 1, 2) == 31);
    EXPECT(lkb::cap(32, 0, 2) == 31);
    EXPECT(lkb::cap(32, 10, 2) == 4);
    EXPECT(lkb::cap(32, 11, 2) == 2);
    EXPECT(lkb::cap(32, 16, 2) == 2);
    EXPECT(lkb::cap(32, 8, 3) == 3);
    EXPECT(lkb::cap(32, 1, 5) == 31);

    {
        std::vector<int> rows(8, 3), lims(8, 2);
        rows[0] = 9; lims[0] = 8;
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[0] == 9 && lims[0] == 8);
        EXPECT(total(rows) == 30);
    }
    {
        std::vector<int> rows(8, 3), lims(8, 2);
        rows[0] = 11; lims[0] = 10;
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[0] == 11);
        EXPECT(total(rows) == 32);
    }
    {
        std::vector<int> rows = {9, 9, 9, 3}, lims = {8, 8, 8, 2};
        lkb::fit(rows, lims, 2, 24);
        EXPECT(total(rows) <= 24);
        EXPECT(rows[3] == 3 && lims[3] == 2);
        EXPECT(rows[0] >= 3 && rows[1] >= 3 && rows[2] >= 3);
        for (size_t i = 0; i < rows.size(); i++) EXPECT(lims[i] <= rows[i] - 1);
    }
    {
        std::vector<int> rows(11, 3), lims(11, 2);
        rows[5] = 9; lims[5] = 8;
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[5] == 3 && lims[5] == 2);
        EXPECT(total(rows) == 33);
    }
    {
        std::vector<int> rows = {20, 3}, lims = {19, 2};
        lkb::fit(rows, lims, 2, 32);
        EXPECT(rows[0] == 20 && lims[0] == 19);
    }
    {
        const int big = 1 << 30;
        EXPECT(lkb::draft_rows(16, 2, lkb::cap(32, 8, 2), big, 0, 4) == 8);
        EXPECT(lkb::draft_rows(16, 2, lkb::cap(32, 5, 2), big, 0, 4) == 16);
        EXPECT(lkb::draft_rows(16, 2, lkb::cap(32, 4, 2), big, 0, 4) == 16);
        EXPECT(lkb::draft_rows(12, 2, lkb::cap(32, 8, 2), big, 0, 4) == 8);
        EXPECT(lkb::draft_rows(3, 2, big, big, 0, 4) == 2);
        EXPECT(lkb::draft_rows(7, 2, big, big, 0, 4) == 4);
        EXPECT(lkb::draft_rows(16, 2, big, 9, 0, 4) == 8);
        EXPECT(lkb::draft_rows(16, 2, big, big, 4, 4) == 4);
        EXPECT(lkb::draft_rows(16, 2, big, -5, 0, 4) == 2);
        EXPECT(lkb::draft_rows(16, 2, big, big, 0, 1) == 16);
        EXPECT(lkb::long_pick(10, 30, 12, 16, 2) == 0);
        EXPECT(lkb::long_pick(12, 30, 12, 16, 2) == 16);
        EXPECT(lkb::long_pick(12, 9, 12, 16, 2) == 9);
        EXPECT(lkb::long_pick(12, 2, 12, 16, 2) == 0);
        EXPECT(lkb::long_pick(40, 30, 0, 16, 2) == 0);
        EXPECT(lkb::long_pick(40, 30, 12, 2, 2) == 0);
        EXPECT(lkb::live_rows(12, 2, 32, 5, -1, 1000, 4) == 13);
        EXPECT(lkb::live_rows(2, 2, 32, 5, -1, 1000, 4) == 0);
        EXPECT(lkb::live_rows(0, 2, 32, 5, -1, 1000, 4) == 0);
        EXPECT(lkb::live_rows(12, 2, 32, 8, -1, 1000, 4) == 9);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, 1000, 4) == 17);
        EXPECT(lkb::live_rows(16, 2, 32, 5, 5, 1000, 4) == 5);
        EXPECT(lkb::live_rows(16, 2, 32, 5, 2, 1000, 4) == 0);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, 5, 4) == 5);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, -3, 4) == 0);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, 1000, 1) == 17);
        for (int nrun = 1; nrun <= 8; nrun++)
            for (int blk = 0; blk <= 32; blk++) {
                const int r = lkb::live_rows(blk, 2, 32, nrun, -1, 1000, 4);
                const int cp = lkb::cap(32, nrun, 2);
                int L = blk;
                if (L > cp) L = cp;
                L = lkb::draft_rows(L, 2, 1 << 30, 1000, 0, 4);
                const int expect = (blk > 2 && L > 2) ? 1 + std::max(2, L) : 0;
                EXPECT(r == expect);
            }
    }
    {
        lkb::LiveSlot s{-1, 100000, 0, 0};
        lkb::live_step(s, 12, 3, 2, 32, 5, 4);
        EXPECT(s.rows == 13);
        lkb::LiveSlot t{10, 100000, 0, 0};
        int steps = 0;
        while (t.rem > 0 && steps < 20) {
            lkb::live_step(t, 16, 3, 2, 32, 5, 4);
            const int rem_after = std::max(0, t.rem - 3);
            if (rem_after > 0) EXPECT(t.rows == 0 || t.rows - 1 <= rem_after - 1);
            else EXPECT(t.rows == 0 || t.rows - 1 <= (1 << 30));
            t.rem = rem_after;
            t.pos += 3;
            steps++;
        }
        EXPECT(steps == 4);
        lkb::LiveSlot u{-1, 20, 15, 0};
        lkb::live_step(u, 16, 3, 2, 32, 5, 4);
        EXPECT(u.rows == 0);
        lkb::LiveSlot v{-1, 60, 10, 0};
        lkb::live_step(v, 16, 3, 2, 32, 5, 4);
        EXPECT(v.rows == 17);
        for (int rem = -1; rem <= 40; rem++)
            for (int room = -4; room <= 60; room += 3)
                for (int nrun = 1; nrun <= 8; nrun++)
                    for (int blk = 0; blk <= 32; blk += 2)
                        for (int c = 1; c <= 8; c += 3) {
                            lkb::LiveSlot x{rem, room + 5, 5, 0};
                            lkb::live_step(x, blk, c, 2, 32, nrun, 4);
                            EXPECT(x.rows == 0 || x.rows >= 5);
                            EXPECT(x.rows <= 1 + lkb::cap(32, nrun, 2));
                            EXPECT(x.rows == 0 || (x.rows - 1) % 4 == 0);
                            const int rem_after = rem >= 0 ? std::max(0, rem - c) : -1;
                            if (x.rows > 0 && rem_after > 0) EXPECT(x.rows - 1 <= rem_after - 1);
                            if (x.rows > 0) EXPECT(x.rows - 1 <= room + 5 - 5 - c - 2);
                        }
    }
    if (fails) return 1;
    printf("lk_budget_unit: ok\n");
    return 0;
}
