#include "lk_budget.h"
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include <climits>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

static int total(const std::vector<int>& v) { int t = 0; for (int x : v) t += x; return t; }

int main() {
    EXPECT(lkb::cap(32, 8, 2) == 2);   // [w64] fair share: (32 - 7 * 3) / 8 = 1 -> at least kb
    EXPECT(lkb::cap(32, 4, 2) == 5);   // [w64] (32 - 3 * 3) / 4
    EXPECT(lkb::cap(32, 1, 2) == 31);
    EXPECT(lkb::cap(32, 0, 2) == 31);
    EXPECT(lkb::cap(32, 10, 2) == 2);  // [w64] (32 - 9 * 3) / 10 = 0 -> kb
    EXPECT(lkb::cap(32, 11, 2) == 2);
    EXPECT(lkb::cap(32, 16, 2) == 2);
    EXPECT(lkb::cap(32, 8, 3) == 3);
    EXPECT(lkb::cap(32, 1, 5) == 31);
    // [w64] the real budget: 65 rows, 1 anchor + 64 drafts, fair share among the segments of the step
    EXPECT(lkb::cap(65, 1, 2) == 64);
    EXPECT(lkb::cap(65, 2, 2) == 31);
    EXPECT(lkb::cap(65, 4, 2) == 14);
    EXPECT(lkb::cap(65, 8, 2) == 5);
    // [w64] the segment rows and their limit at the wide boundary: 1 + 64 rows, lim 64
    {
        const lkb::SegRows w = lkb::seg_rows(65, -1, 2, 65);
        EXPECT(w.rows == 65 && w.lim == 64);
        const lkb::SegRows n = lkb::seg_rows(65, 40, 2, 65);  // 40 tokens left in the reply: 40 rows, lim 39
        EXPECT(n.rows == 40 && n.lim == 39);
    }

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
        EXPECT(lkb::draft_rows(16, 2, lkb::cap(32, 8, 2), big, 0, 4) == 2);   // [w64] cap 2
        EXPECT(lkb::draft_rows(16, 2, lkb::cap(32, 5, 2), big, 0, 4) == 4);  // [w64] cap (32 - 4 * 3) / 5 = 4
        EXPECT(lkb::draft_rows(16, 2, lkb::cap(32, 4, 2), big, 0, 4) == 4);  // [w64] cap 5, in steps of 4 -> 4
        EXPECT(lkb::draft_rows(12, 2, lkb::cap(32, 8, 2), big, 0, 4) == 2);   // [w64] cap 2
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
        EXPECT(lkb::live_rows(12, 2, 32, 5, -1, 1000, 4) == 5);   // [w64] cap(32,5,2) = 4
        EXPECT(lkb::live_rows(2, 2, 32, 5, -1, 1000, 4) == 0);
        EXPECT(lkb::live_rows(0, 2, 32, 5, -1, 1000, 4) == 0);
        EXPECT(lkb::live_rows(12, 2, 32, 8, -1, 1000, 4) == 0);   // [w64] cap(32,8,2) = 2: no long rows
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, 1000, 4) == 5);   // [w64] cap 4
        EXPECT(lkb::live_rows(16, 2, 32, 5, 5, 1000, 4) == 5);
        EXPECT(lkb::live_rows(16, 2, 32, 5, 2, 1000, 4) == 0);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, 5, 4) == 5);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, -3, 4) == 0);
        EXPECT(lkb::live_rows(16, 2, 32, 5, -1, 1000, 1) == 5);   // [w64] cap 4, quantum 1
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
        EXPECT(s.rows == 5);  // [w64] fair share at nrun = 5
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
        EXPECT(v.rows == 5);  // [w64] fair share at nrun = 5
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
                            if (x.rows > 0) EXPECT(x.rows - 1 <= room + 5 - 5 - c - 3);
                        }
    }
    {
        EXPECT(!lkb::scan_win(0, 0, 0).ok && !lkb::scan_win(1, 0, 0).ok && !lkb::scan_win(5, 1, 0).ok && lkb::scan_win(2, 0, 0).ok);
        const lkb::ScanWin a = lkb::scan_win(100, 0, 0);
        EXPECT(a.nc == 100 && a.start == 0 && a.total == 100 && lkb::scan_pos(a, 0, 0) == 0 && lkb::scan_pos(a, 0, 98) == 98);
        const lkb::ScanWin b = lkb::scan_win(100, 0, 30);
        EXPECT(b.nc == 30 && b.start == 70 && lkb::scan_pos(b, 0, 0) == 70 && lkb::scan_pos(b, 0, 28) == 98);
        const lkb::ScanWin c = lkb::scan_win(100, 0, 500);
        EXPECT(c.nc == 100 && c.start == 0);
        const lkb::ScanWin w = lkb::scan_win(10, 100, 30);
        EXPECT(w.nc == 30 && w.total == 100 && w.start == -20);
        EXPECT(lkb::scan_pos(w, 100, 0) == 80 && lkb::scan_pos(w, 100, 19) == 99 && lkb::scan_pos(w, 100, 20) == 0 && lkb::scan_pos(w, 100, 28) == 8);
        const lkb::ScanWin x = lkb::scan_win(10, 100, 0);
        EXPECT(x.nc == 100 && lkb::scan_pos(x, 100, 0) == 10 && lkb::scan_pos(x, 100, 98) == 8);
        const lkb::ScanWin y = lkb::scan_win(50, 100, 20);
        EXPECT(y.start == 30 && lkb::scan_pos(y, 100, 0) == 30 && lkb::scan_pos(y, 100, 18) == 48);
        const lkb::ScanWin z = lkb::scan_win(2, 7, 7);
        EXPECT(z.nc == 7 && lkb::scan_pos(z, 7, 0) == 2 && lkb::scan_pos(z, 7, 5) == 0);
    }
    {
        srand(11);
        long long checked = 0;
        for (int round = 0; round < 400; round++) {
            const int cap = 8 + rand() % 120;
            lkb::Ring rg{cap, 0, 0, false};
            std::vector<int> cd(cap + 64, -1);
            int stamp = 0, last_pos = -1, last_n = 0;
            bool circ_wrapped_seen = false;
            for (int add = 0; add < 60; add++) {
                int n = 1 + rand() % (round % 3 == 0 ? cap + 5 : cap / 3 + 1);
                if (n > cap - 1) n = cap - 1;
                const int wp = rg.begin(n);
                EXPECT(wp >= 0 && wp + n + 1 <= cap);
                for (int i = 0; i < n; i++) cd[wp + i] = ++stamp;
                cd[wp + n] = -1;
                rg.end(n);
                last_pos = wp;
                last_n = n;
                circ_wrapped_seen |= rg.wrapped;
                for (int circ = 0; circ < 2; circ++) {
                    const int head = rg.head(circ), ring = rg.size_word(circ);
                    EXPECT(rg.pos <= rg.fill && rg.fill <= cap);
                    if (!rg.wrapped) EXPECT(head == rg.fill && ring == 0);
                    else if (!circ) EXPECT(head == rg.pos && ring == 0);
                    else EXPECT(head == rg.pos && ring == rg.fill);
                    for (int scan : {0, 1, 2, 5, cap / 2, cap, cap * 3}) {
                        const lkb::ScanWin win = lkb::scan_win(head, ring, scan);
                        const int tot = ring > 0 ? ring : head;
                        EXPECT(win.ok == (head >= 2 && tot >= 2));
                        if (!win.ok) continue;
                        EXPECT(win.total == tot && win.nc >= 1 && win.nc <= tot);
                        EXPECT(win.nc == ((scan > 0 && tot > scan) ? scan : tot));
                        int prev = -1;
                        bool saw_last = false, saw_first = false;
                        for (int jj = 0; jj < win.nc - 1; jj++) {
                            const int j = lkb::scan_pos(win, ring, jj);
                            checked++;
                            EXPECT(j >= 0 && j < tot);
                            if (prev >= 0) EXPECT(j == (ring > 0 ? (prev + 1) % tot : prev + 1));
                            prev = j;
                            EXPECT(j != head - 1);
                            if (ring == 0) EXPECT(j >= head - win.nc && j <= head - 2);
                            if (j == wp + n - 1) saw_last = true;
                            if (j == wp) saw_first = true;
                        }
                        if (win.nc >= 2) EXPECT(prev == (head - 2 + tot) % tot);
                        EXPECT(cd[(head - 1 + tot) % tot] == -1 || ring > 0 || head == rg.fill);
                        if (head == wp + n + 1) {
                            EXPECT(win.nc < 2 || saw_last);
                            if (win.nc - 1 >= n) EXPECT(saw_first);
                        }
                    }
                }
            }
            if (round == 0) EXPECT(circ_wrapped_seen);
        }
        EXPECT(checked > 100000);
    }
    {
        lkb::Ring rg{20, 0, 0, false};
        EXPECT(rg.begin(5) == 0); rg.end(5);
        EXPECT(rg.pos == 6 && rg.fill == 6 && !rg.wrapped && rg.head() == 6 && rg.size_word() == 0);
        EXPECT(rg.begin(10) == 6); rg.end(10);
        EXPECT(rg.pos == 17 && rg.fill == 17 && !rg.wrapped);
        EXPECT(rg.begin(5) == 0 && rg.wrapped); rg.end(5);
        EXPECT(rg.pos == 6 && rg.fill == 17 && rg.head() == 6 && rg.size_word() == 17 && rg.head(false) == 6 && rg.size_word(false) == 0);
        EXPECT(rg.begin(19) == 0); rg.end(19);
        EXPECT(rg.pos == 20 && rg.fill == 20 && rg.head() == 20);
    }

    // [w64-aimd] the adaptive long-lookup window: the first long step of a run starts at wdef (16), a fully accepted
    // match doubles the window (up to wmax), a partial one halves it (down to wmin); the inputs are clamped, so a
    // nonsense env never asks for a zero or negative window
    {
        EXPECT(lkb::aimd_width(0, false, 8, 48) == 16);       // the first long step: wdef, not the maximum
        EXPECT(lkb::aimd_width(0, true, 8, 48) == 16);        // nothing was accepted yet: still wdef
        EXPECT(lkb::aimd_width(16, true, 8, 48) == 32);       // all accepted: doubled
        EXPECT(lkb::aimd_width(24, true, 8, 48) == 48);       // doubled, capped at wmax
        EXPECT(lkb::aimd_width(32, true, 8, 48) == 48);
        EXPECT(lkb::aimd_width(48, true, 8, 48) == 48);       // already at the cap
        EXPECT(lkb::aimd_width(17, false, 8, 48) == 8);       // 8.5 -> 8, exactly wmin
        EXPECT(lkb::aimd_width(32, false, 8, 48) == 16);      // a partial match halves the window
        EXPECT(lkb::aimd_width(8, false, 8, 63) == 8);        // halved to 4, never below wmin
        EXPECT(lkb::aimd_width(62, true, 8, 63) == 63);       // 124 -> the cap
        EXPECT(lkb::aimd_width(0, false, 8, 63, 24) == 24);   // a caller-set default, here measured for this run
        EXPECT(lkb::aimd_width(0, false, 8, 48, 2) == 8);     // wdef below wmin is the floor
        EXPECT(lkb::aimd_width(0, false, 8, 48, 999) == 48);  // wdef above wmax is the cap
        // a nonsense env (wmax < wmin, wmin <= 0, wdef or last out of range, a negative last) never yields a zero,
        // negative or out-of-range window; last <= 0 always gives clamp(wdef) and the rest is monotone in last
        for (int wmin : {-8, 0, 1, 8, 100, 1 << 30})
            for (int wmax : {-8, 0, 1, 8, 48, 100, 1 << 30})
                for (int wdef : {-9, 0, 1, 16, 48, 1 << 30})
                    for (bool full : {false, true}) {
                        const int lo = std::max(1, wmin), hi = std::max(lo, wmax);
                        const int w0 = std::min(hi, std::max(lo, wdef));
                        for (int last : {-9, -1, 0}) EXPECT(lkb::aimd_width(last, full, wmin, wmax, wdef) == w0);
                        int prev = -1;
                        for (int last : {1, 2, 3, 7, 8, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 62, 63, 64, 1000, 1 << 30, INT_MAX}) {
                            const int w = lkb::aimd_width(last, full, wmin, wmax, wdef);
                            EXPECT(w >= lo && w <= hi);
                            if (prev >= 0) EXPECT(w >= prev);
                            prev = w;
                        }
                    }
    }

    if (fails) return 1;
    printf("lk_budget_unit: ok\n");
    return 0;
}
