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

    // [w64-batch] the row ceiling of one launch: the mandatory plain rows of every slot plus the 14 paid marginal rows
    // of the measured optimum, never above MAXM
    {
        EXPECT(lkb::row_ceiling(64, 1, 2) == 17);   // 3 plain rows + 14 = the measured optimum (W16)
        EXPECT(lkb::row_ceiling(65, 1, 2) == 17);
        EXPECT(lkb::row_ceiling(64, 4, 2) == 26);   // 4 * 3 mandatory + one launch's 14
        EXPECT(lkb::row_ceiling(32, 8, 2) == 32);   // 8 * 3 + 14 = 38, but the launch cannot spend more than MAXM
        EXPECT(lkb::row_ceiling(14, 4, 2) == 14);   // MAXM is hard, even below the plain rows
        EXPECT(lkb::row_ceiling(64, 1, 4) == 19);   // a longer plain plan moves the mandatory rows, not the paid ones
        EXPECT(lkb::row_ceiling(64, 1, 1) == 16);
        EXPECT(lkb::row_ceiling(64, 1, 0) == 16);   // kb is clamped to at least one draft
        EXPECT(lkb::row_ceiling(0, 1, 2) == 17);    // no hard budget: the measured cost ceiling
        EXPECT(lkb::row_ceiling(-5, 1, 2) == 17);
        EXPECT(lkb::row_ceiling(64, 0, 2) == 17);   // no slots: one slot
        EXPECT(lkb::row_ceiling(64, -3, 2) == 17);
        int prev = 0;
        for (int maxm = -3; maxm <= 80; maxm++) {
            const int c = lkb::row_ceiling(maxm, 3, 2);
            EXPECT(c >= 0 && (maxm <= 0 || c <= maxm));
            if (maxm > 0) EXPECT(c >= prev);
            if (maxm > 0) prev = c;
        }
        for (int nrun = 1; nrun <= 8; nrun++) EXPECT(lkb::row_ceiling(64, nrun, 2) == std::min(64, nrun * 3 + 14));
        const int big = lkb::row_ceiling(INT_MAX, 1 << 20, 1 << 20);  // nonsense geometry: no overflow, no negative
        EXPECT(big > 0 && big <= INT_MAX);
    }

    // [w64-batch] no match or a match at or below the plain plan: kb drafts (the plain plan), never a long step
    {
        EXPECT(lkb::batch_width(0, 2, 4, 64, 0, 0, 8, 48) == 2);
        EXPECT(lkb::batch_width(-5, 2, 4, 64, 0, 0, 8, 48) == 2);
        EXPECT(lkb::batch_width(2, 2, 4, 64, 0, 0, 8, 48) == 2);   // match == kb
        EXPECT(lkb::batch_width(3, 4, 4, 64, 0, 0, 8, 48) == 4);   // match shorter than kb
        EXPECT(lkb::batch_width(0, -3, 1, 64, 0, 0, 8, 48) == 1);  // kb clamped to one draft
    }

    // [w64-batch] one slot with a long match: the match itself, bounded by wmax and the budget; a match one token past
    // kb still buys one row past the plain plan (kb + 1 drafts)
    {
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 0, 8, 48) == 40);   // cap(64,1,2) = 63: the match is the bound
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 0, 8, 16) == 16);   // wmax
        EXPECT(lkb::batch_width(100, 2, 1, 64, 0, 0, 8, 48) == 48);  // match above wmax
        EXPECT(lkb::batch_width(12, 2, 1, 64, 0, 0, 8, 48) == 12);
        EXPECT(lkb::batch_width(3, 2, 1, 64, 0, 0, 8, 48) == 3);     // kb + 1 drafts
        EXPECT(lkb::batch_width(3, 2, 1, 64, 0, 0, 1, 48) == 3);     // wmin below kb + 1 is the floor
        EXPECT(lkb::batch_width(3, 2, 1, 64, 0, 0, 100, 48) == 3);   // wmin above the match cannot lift the width
        EXPECT(lkb::batch_width(40, 2, 1, 24, 0, 0, 8, 48) == 23);   // cap(24,1,2) = 23
    }

    // [w64-batch] the fair share of the launch: 4 slots of a 64-row launch get 13 drafts each (56 rows), a tighter MAXM
    // gives less, and a MAXM that only fits the plain plan gives every slot kb (the [w64] complaint was 4 x 16 = 68 > 64)
    {
        EXPECT(lkb::cap(64, 4, 2) == 13);
        int sum = 0;
        for (int i = 0; i < 4; i++) sum += 1 + lkb::batch_width(40, 2, 4, 64, 0, 0, 8, 48);
        EXPECT(sum == 56 && sum <= 64);
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 0, 8, 48) == 13);
        EXPECT(lkb::batch_width(40, 2, 4, 40, 0, 0, 8, 48) == 7);    // cap(40,4,2) = 7
        EXPECT(lkb::batch_width(40, 2, 4, 24, 0, 0, 8, 48) == 3);    // cap(24,4,2) = 3
        EXPECT(lkb::batch_width(40, 2, 4, 14, 0, 0, 8, 48) == 2);    // cap(14,4,2) = kb: no long step fits
        EXPECT(lkb::batch_width(40, 2, 4, 200, 0, 0, 8, 48) == 40);  // MAXM above the match: the match is the bound
        EXPECT(4 * (1 + 16) == 68 && 68 > 64);                       // why 4 wide slots cannot be planned at 16
        // only two of the four slots have a long match: they are the only wide ones, and the launch still fits
        // (2 * (1 + 7) + 2 * (1 + 2) = 22 <= 40; the two plain slots cost 3 rows each)
        int two = 2 * (1 + lkb::batch_width(40, 2, 4, 40, 0, 0, 8, 48));
        two += 2 * (1 + lkb::batch_width(0, 2, 4, 40, 0, 0, 8, 48));
        EXPECT(two == 22 && two <= 40);
    }

    // [w64-batch] rows_used above the cost ceiling: every slot sheds its share of the overage, so an over-wide step
    // lands at or under the ceiling on the next step
    {
        EXPECT(lkb::batch_width(40, 2, 1, 64, 17, 0, 8, 48) == 40);        // exactly at the ceiling: nothing to shed
        EXPECT(lkb::batch_width(40, 2, 1, 64, 18, 0, 8, 48) == 39);
        EXPECT(lkb::batch_width(40, 2, 1, 64, 33, 0, 8, 48) == 24);        // 40 - (33 - 17)
        EXPECT(lkb::batch_width(40, 2, 1, 64, 64, 0, 8, 48) == 8);         // far above: down to wmin
        EXPECT(lkb::batch_width(40, 2, 1, 64, 64, 0, 8, 48, 0) == 40);     // row_ceiling = 0 disables the cost gate
        EXPECT(lkb::batch_width(40, 2, 4, 64, 33, 0, 8, 48) == 9);         // 13 - ceil((33 - 17) / 4)
        EXPECT(lkb::batch_width(40, 2, 4, 64, 64, 0, 8, 48) == 8);         // floor at wmin
        EXPECT(lkb::batch_width(40, 2, 4, 64, 33, 0, 8, 48, 32) == 12);    // a fixture whose ceiling is 32: shed one
    }

    // [w64-batch] back-off: three fallbacks in a row halve the width (again every three), down to wmin
    {
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 0, 8, 48) == 40);
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 1, 8, 48) == 40);   // one or two fallbacks: still plan wide
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 2, 8, 48) == 40);
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 3, 8, 48) == 20);   // three: half
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 6, 8, 48) == 10);   // six: half again
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 9, 8, 48) == 8);    // nine: 40 / 16 = 2 -> floor wmin
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 3, 8, 48) == 8);    // 13 / 2 = 6 -> floor wmin
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 3, 1, 48) == 6);    // wmin 1: the halved width itself
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 3, 100, 48) == 13); // wmin above the fair share cannot lift it
        EXPECT(lkb::batch_width(40, 2, 1, 64, 64, 0, 1, 48) == 3);   // the overage cannot cut below kb + 1 drafts
        EXPECT(lkb::batch_width(40, 2, 1, 64, 64, 0, 0, 48) == 3);
        EXPECT(lkb::batch_width(40, 2, 1, 64, 0, 12, 1, 48) == 3);   // 40 / 16 = 2 -> floor kb + 1
        EXPECT(lkb::batch_width(40, 4, 1, 64, 64, 0, 1, 48) == 5);   // kb = 4: the floor is kb + 1 = 5
    }

    // [w64-batch] nonsense env: wmax at or below kb disables the long step, wmin above the allowed width does not lift
    // it, and no combination yields a zero, negative or over-budget width
    {
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 0, 8, 2) == 2);   // wmax == kb
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 0, 8, 1) == 2);
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 0, 100, 48) == 13);
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 0, 0, 48) == 13);
        EXPECT(lkb::batch_width(40, 2, 4, 64, 0, 0, -7, 48) == 13);
        EXPECT(lkb::batch_width(3, 2, 4, 64, 0, 0, 0, 48) == 3);
        for (int kb : {-2, 0, 1, 2, 4, 8})
            for (int wmin : {-8, 0, 1, 8, 100, INT_MAX})
                for (int wmax : {-8, 0, 1, 2, 3, 8, 48, INT_MAX})
                    for (int match : {-1, 0, 1, 2, 3, 16, 40, INT_MAX})
                        for (int used : {-5, 0, 17, 33, 64})
                            for (int fb : {0, 3, 9})
                                for (int nrun : {0, 1, 4, 8})
                                    for (int maxm : {0, 14, 24, 64}) {
                                        const int k = std::max(1, kb);
                                        const int w = lkb::batch_width(match, kb, nrun, maxm, used, fb, wmin, wmax);
                                        EXPECT(w >= k);
                                        EXPECT(w <= lkb::cap(maxm, nrun, k));
                                        if (w > k) {
                                            EXPECT(w >= k + 1 && w <= wmax && w <= match);
                                            EXPECT(w <= lkb::cap(maxm, nrun, k));
                                        }
                                    }
    }

    // [w64-batch] monotone: a smaller MAXM, more slots, more overage or more fallbacks never widen a slot; a longer
    // match never narrows it
    {
        for (int nrun : {1, 2, 4, 8}) {
            int prev = INT_MAX;
            for (int maxm = 80; maxm >= 0; maxm--) {
                const int w = lkb::batch_width(40, 2, nrun, maxm, 0, 0, 8, 48);
                EXPECT(w <= prev);
                prev = w;
            }
        }
        int prev = 0;
        for (int nrun = 0; nrun <= 10; nrun++) {   // 0 = one slot
            const int w = lkb::batch_width(40, 2, nrun, 64, 0, 0, 8, 48);
            if (nrun > 0) EXPECT(w <= prev);
            prev = w;
        }
        prev = 0;
        for (int match = 0; match <= 40; match++) {
            const int w = lkb::batch_width(match, 2, 4, 64, 0, 0, 8, 48);
            EXPECT(w >= prev);
            prev = w;
        }
        prev = INT_MAX;
        for (int used = -5; used <= 70; used++) {
            const int w = lkb::batch_width(40, 2, 4, 64, used, 0, 8, 48);
            EXPECT(w <= prev);
            prev = w;
        }
        prev = INT_MAX;
        for (int fb = 0; fb <= 20; fb++) {
            const int w = lkb::batch_width(40, 2, 4, 64, 0, fb, 8, 48);
            EXPECT(w <= prev);
            prev = w;
        }
    }

    // [w64-batch] the composed plan: rows = 1 + the batch_width drafts, lim = rows - 1; the plain plan is kb + 1 rows
    {
        const lkb::BatchPlan p0 = lkb::batch_seg_rows(0, 2, 4, 64, 0, 0, 8, 48);
        EXPECT(p0.rows == 3 && p0.lim == 2);
        const lkb::BatchPlan p1 = lkb::batch_seg_rows(40, 2, 1, 64, 0, 0, 8, 48);
        EXPECT(p1.rows == 41 && p1.lim == 40);
        const lkb::BatchPlan p4 = lkb::batch_seg_rows(40, 2, 4, 64, 0, 0, 8, 48);
        EXPECT(p4.rows == 14 && p4.lim == 13);
        const lkb::BatchPlan pq = lkb::batch_seg_rows(40, 2, 4, 64, 0, 0, 8, 48, -1, 4);
        EXPECT(pq.rows == 13 && pq.lim == 12);   // 13 drafts in steps of 4 -> 12
        const lkb::BatchPlan pmin = lkb::batch_seg_rows(3, 2, 4, 64, 0, 0, 8, 48, -1, 4);
        EXPECT(pmin.rows == 3 && pmin.lim == 2);  // q = 4 rounds the minimal long step back to the plain plan
        const lkb::BatchPlan pc = lkb::batch_seg_rows(40, 2, 1, 64, 33, 0, 8, 48);
        EXPECT(pc.rows == 25 && pc.lim == 24);    // the over-ceiling shrink
        const lkb::BatchPlan pr = lkb::batch_seg_rows(40, 2, 4, 64, 0, 0, 8, 48, 0);
        EXPECT(pr.rows == 14 && pr.lim == 13);    // row_cap = 0 disables the cost gate
        // the composed plan by the default cost ceiling: at the ceiling no shrink, one row over it shrinks by one
        const int rc = lkb::row_ceiling(64, 1, 2);
        EXPECT(rc == 17);
        EXPECT(lkb::batch_seg_rows(40, 2, 1, 64, rc, 0, 8, 48).rows == 41);
        EXPECT(lkb::batch_seg_rows(40, 2, 1, 64, rc + 1, 0, 8, 48).rows == 40);
        // the invariant, in the form that holds for a tight budget and a tiny wmax: rows == kb + 1 <=> match <= kb
        // (the plain plan); a long plan is > kb + 1 exactly when the budget and wmax allow a long step at all
        for (int kb : {1, 2, 4})
            for (int match : {-1, 0, 1, 2, 3, 4, 8, 16, 40})
                for (int maxm : {12, 24, 64})
                    for (int wmax : {2, 3, 8, 48})
                        for (int nrun : {1, 4}) {
                            const int k = std::max(1, kb);
                            const lkb::BatchPlan p = lkb::batch_seg_rows(match, kb, nrun, maxm, 0, 0, 8, wmax);
                            EXPECT(p.rows == p.lim + 1 && p.rows >= k + 1);
                            EXPECT(p.rows == 1 + lkb::batch_width(match, k, nrun, maxm, 0, 0, 8, wmax));
                            if (match <= k) EXPECT(p.rows == k + 1 && p.lim == k);
                            const bool fits = lkb::cap(maxm, nrun, k) > k && wmax > k;
                            if (match > k && fits) EXPECT(p.rows > k + 1 && p.lim > k);
                        }
    }

    // [w64-ema] the window follows the EMA of the accepted length, SGLang's rule on the host: the first sample
    // initialises the EMA (ema < 0), warmup updates it on every call, afterwards one call in update_every updates and
    // every other call returns the width of the frozen EMA; the width is clamp(round(ema), wmin, wmax) and kb means the
    // plain plan (no long step)
    {
        float e = -1.0f;
        EXPECT(lkb::ema_width(e, 16, 2, 8, 48) == 16);          // not initialised: the first sample is the EMA
        EXPECT(e == 16.0f);
        int st = 0;
        EXPECT(lkb::ema_width(e, 16, 2, 8, 48, 0.2f, 10, 5, &st) == 16);   // warmup call: updates, the sample is a no-op
        EXPECT(st == 1 && e == 16.0f);
        e = -1.0f; st = 0;
        EXPECT(lkb::ema_width(e, 16, 2, 8, 48, 0.2f, 10, 5, &st) == 16);   // call 1: the first sample is the EMA itself
        EXPECT(st == 1 && e == 16.0f);
        for (int i = 2; i <= 10; i++) {                          // warmup: every call updates, so the EMA converges early
            const int w = lkb::ema_width(e, 40, 2, 8, 48, 0.2f, 10, 5, &st);
            EXPECT(st == i);                                     // the caller's counter counts every call
            EXPECT(w == (int)(e + 0.5f));                        // and the width is the rounded EMA
        }
        const float e10 = e;
        EXPECT(e10 > 36.7f && e10 < 36.9f);                      // 40 - 24 * 0.8^9 = 36.78
        for (int i = 11; i <= 14; i++) {                         // calls 11..14 are not update turns
            const int w = lkb::ema_width(e, 1, 2, 8, 48, 0.2f, 10, 5, &st);
            EXPECT(st == i && e == e10);                         // the EMA is untouched, so the width is the previous one
            EXPECT(w == 37);                                     // 36.78 -> 37
        }
        EXPECT(lkb::ema_width(e, 1, 2, 8, 48, 0.2f, 10, 5, &st) == 30);   // call 15 updates: 36.78 + 0.2 * (1 - 36.78)
        EXPECT(st == 15 && e < e10);
        for (int i = 16; i <= 19; i++)                           // and the next cadence starts over
            EXPECT(lkb::ema_width(e, 48, 2, 8, 48, 0.2f, 10, 5, &st) == 30);
        EXPECT(st == 19);
        { float q = -1.0f;                                       // no counter: no cadence, so every call updates
          EXPECT(lkb::ema_width(q, 16, 2, 8, 48) == 16);
          EXPECT(lkb::ema_width(q, 40, 2, 8, 48) == 21);         // 16 + 0.2 * 24 = 20.8
          EXPECT(q > 20.7f && q < 20.9f); }
        { float z = -1.0f; int zs = 0;                           // warmup 0: only the initialisation is ungated
          EXPECT(lkb::ema_width(z, 16, 2, 8, 48, 0.2f, 0, 5, &zs) == 16);
          EXPECT(lkb::ema_width(z, 40, 2, 8, 48, 0.2f, 0, 5, &zs) == 16);   // call 2: not an update turn
          EXPECT(z == 16.0f && zs == 2);
          for (int i = 3; i <= 5; i++) (void)lkb::ema_width(z, 40, 2, 8, 48, 0.2f, 0, 5, &zs);
          EXPECT(zs == 5 && z > 20.7f && z < 20.9f); }         // call 5 is the first update after the initialisation

        float h = -1.0f;                                         // rounding: half up, so 15.5 is 16
        EXPECT(lkb::ema_width(h, 16, 2, 1, 48, 0.5f) == 16);
        EXPECT(lkb::ema_width(h, 15, 2, 1, 48, 0.5f) == 16);     // 15.5
        EXPECT(lkb::ema_width(h, 15, 2, 1, 48, 0.5f) == 15);     // 15.25
        EXPECT(lkb::ema_width(h, 15, 2, 1, 48, 0.5f) == 15);     // 15.125
        { float g = -1.0f;
          EXPECT(lkb::ema_width(g, 17, 2, 1, 48, 0.5f) == 17);
          EXPECT(lkb::ema_width(g, 16, 2, 1, 48, 0.5f) == 17); }  // 16.5 -> 17

        { float c = -1.0f; EXPECT(lkb::ema_width(c, 1000, 2, 8, 48) == 48);   // wmax, and the EMA is held there
          EXPECT(c == 48.0f); }
        { float c = -1.0f; EXPECT(lkb::ema_width(c, 3, 2, 8, 48) == 8);       // wmin: the window probes past the EMA
          EXPECT(c == 3.0f); }
        { float c = -1.0f; EXPECT(lkb::ema_width(c, 1000, 2, 1, 8) == 8); }    // a narrower wmax
        { float f = -1.0f; EXPECT(lkb::ema_width(f, 1, 4, 1, 48) == 4); }      // kb is the plain plan, not a long step
        { float f = -1.0f; EXPECT(lkb::ema_width(f, 4, 4, 1, 48) == 4); }
        { float f = -1.0f; EXPECT(lkb::ema_width(f, 5, 4, 1, 48) == 5); }      // one draft past the plain plan
        { float f = -1.0f; EXPECT(lkb::ema_width(f, -9, 4, 1, 48) == 4); }     // a negative sample is clamped to 0
        { float f = -1.0f; EXPECT(lkb::ema_width(f, 1 << 30, 4, 1, 48) == 48); }

        // trajectory 1: a slot that accepts 16, 16, 17, 15 stays at 16 - 17 lifts the EMA to 16.2 and the 15 brings it
        // back to 15.96, both inside the width of 16, so a stable slot does not hunt
        float t1 = -1.0f;
        const int a1[4] = {16, 16, 17, 15};
        int w1[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; i++) w1[i] = lkb::ema_width(t1, a1[i], 2, 8, 48);
        for (int i = 0; i < 4; i++) EXPECT(w1[i] == 16);
        EXPECT(t1 > 15.9f && t1 < 16.1f);
        printf("[w64-ema] accepts 16,16,17,15 -> widths %d %d %d %d (ema %.2f; kb 2, wmin 8, wmax 48)\n",
               w1[0], w1[1], w1[2], w1[3], t1);

        // trajectory 2: a slot that once ran at 16 and then accepts 3, 3, 4 decays toward the plain plan (13, 11, 10);
        // a slot that stops accepting anything at all (accept_len 1 = the bonus token only) lands on kb = 2, no long step
        float t2 = -1.0f;
        (void)lkb::ema_width(t2, 16, 2, 1, 48);
        const int b1 = lkb::ema_width(t2, 3, 2, 1, 48);
        const int b2 = lkb::ema_width(t2, 3, 2, 1, 48);
        const int b3 = lkb::ema_width(t2, 4, 2, 1, 48);
        EXPECT(b1 == 13 && b2 == 11 && b3 == 10);
        EXPECT(b1 < 16 && b2 < b1 && b3 < b2);                   // decaying, not oscillating
        int last = b3, n_low = 0;
        while (last > 2 && n_low < 64) { last = lkb::ema_width(t2, 1, 2, 1, 48); n_low++; }
        EXPECT(last == 2 && n_low < 64);                         // the plain plan
        printf("[w64-ema] seeded 16, accepts 3,3,4 -> widths %d %d %d, then accept_len 1 x %d -> %d (kb 2, wmin 1)\n",
               b1, b2, b3, n_low, last);

        // trajectory 3: one 40-token match between two 2s does not take the window to wmax and back - alpha 0.2 lifts
        // the EMA by a fifth of the gap (10), and the next 2 brings it down to 8 instead of slamming it shut
        float t3 = -1.0f;
        const int s1 = lkb::ema_width(t3, 2, 2, 2, 48);
        const int s2 = lkb::ema_width(t3, 40, 2, 2, 48);
        const int s3 = lkb::ema_width(t3, 2, 2, 2, 48);
        EXPECT(s1 == 2);                                         // the EMA starts at the sample: the plain plan
        EXPECT(s2 == 10);                                        // 2 + 0.2 * 38 = 9.6
        EXPECT(s2 < 48);                                         // never wmax on one sample
        EXPECT(s3 == 8);                                         // 9.6 + 0.2 * (2 - 9.6) = 8.08
        float u = -1.0f;                                         // unsmoothed (alpha 1) it would jump 2 -> 40 -> 2:
        EXPECT(lkb::ema_width(u, 2, 2, 2, 48, 1.0f) == 2);       // that oscillation is what the EMA is there for
        EXPECT(lkb::ema_width(u, 40, 2, 2, 48, 1.0f) == 40);
        EXPECT(lkb::ema_width(u, 2, 2, 2, 48, 1.0f) == 2);
        printf("[w64-ema] accepts 2,40,2 -> widths %d %d %d (alpha 1: 2 40 2)\n", s1, s2, s3);

        // a longer sample never narrows the window, for one update from a fixed EMA
        {
            int prev = 0;
            for (int x = 0; x <= 48; x++) {
                float e0 = 8.0f;
                const int w = lkb::ema_width(e0, x, 2, 1, 48, 0.5f);
                EXPECT(w >= prev);
                prev = w;
            }
        }

        // nonsense input grid: alpha 0, 1, negative and huge; wmin > wmax; kb < 0; accept_len 0, negative and huge;
        // the width stays a positive draft count, never below the plain plan and never above wmax, and the stored
        // EMA stays finite and inside [0, wmax]
        for (float alpha : {-1.0f, 0.0f, 0.2f, 1.0f, 2.0f, 1e9f})
            for (int kb : {-7, 0, 1, 2, 4, 8, 100})
                for (int wmin : {-8, 0, 1, 2, 8, 100, INT_MAX})
                    for (int wmax : {-8, 0, 1, 2, 3, 8, 48, INT_MAX})
                        for (int al : {-5, 0, 1, 2, 3, 16, 1 << 20, INT_MAX}) {
                            const int kk = std::max(1, kb), lo = std::max(1, wmin), hi = std::max(lo, wmax);
                            float eg = -1.0f;
                            int sx = 0;
                            for (int i = 0; i < 6; i++) {
                                const int w = lkb::ema_width(eg, al, kb, wmin, wmax, alpha, 3, 2, &sx);
                                EXPECT(sx == i + 1);
                                EXPECT(w >= kk);
                                EXPECT(w <= std::max(kk, hi));
                                EXPECT(w == kk || (w >= kk + 1 && w <= hi));
                                EXPECT(eg >= 0.0f && eg <= (float)hi);
                            }
                        }
    }

    // [evrows2] per-row survival from the segment's own history: Kaplan-Meier by cohort, pooled across the launch,
    // Beta(1,1) smoothing, and a 1/2-hazard continuation past the deepest offered row.
    {
        // two steps of one segment: 8 of 8 drafts, then 4 of 16
        const int st[2] = {9, 5}, lm[2] = {8, 16}, h[1] = {2};
        std::vector<int> sv((size_t)lkb::ev_max, -1);
        lkb::ev_surv_tables(st, lm, 1, 2, h, lkb::ev_max - 1, sv.data());
        for (int d = 1; d <= 4; d++) EXPECT(sv[d] == ((2 + 1) << 16) / (2 + 2));   // both reached: 3/4
        for (int d = 5; d <= 8; d++) EXPECT(sv[d] == ((1 + 1) << 16) / (2 + 2));   // one reached: 2/4
        for (int d = 9; d <= 16; d++) EXPECT(sv[d] == ((0 + 1) << 16) / (1 + 2));  // offered once, not reached: 1/3
        EXPECT(sv[17] == (sv[16] >> 1));                                           // past the evidence: 1/2 per row
        EXPECT(sv[18] == (sv[17] >> 1));
        EXPECT(sv[1] > sv[5] && sv[5] > sv[9] && sv[9] > sv[17]);                  // monotone, as survival must be
        // a fresh segment with no history of its own inherits the launch's pooled prior
        const int st2[4] = {9, 5, 0, 0}, lm2[4] = {8, 16, 0, 0};
        const int h2[2] = {2, 0};
        std::vector<int> sv2((size_t)2 * lkb::ev_max, -1);
        lkb::ev_surv_tables(st2, lm2, 2, 2, h2, lkb::ev_max - 1, sv2.data());
        for (int d = 1; d <= 16; d++) EXPECT(sv2[lkb::ev_max + d] == sv2[d]);
        // a launch with no history at all stays unknown: alloc_rows_ev must keep today's plan
        const int h0[1] = {0};
        std::vector<int> sv3((size_t)lkb::ev_max, -1);
        lkb::ev_surv_tables(st, lm, 1, 2, h0, lkb::ev_max - 1, sv3.data());
        for (int d = 1; d < lkb::ev_max; d++) EXPECT(sv3[d] == -1);
    }
    // [evrows2] lambda 0 is today's alloc_rows exactly, and every plan keeps the invariants
    {
        const int ms[6] = {0, 8, 16, 32, 64, 5}, vs[6] = {0, 8, 32, 16, 64, 5};
        for (int n = 1; n <= 3; n++)
            for (int kb : {0, 2, 4})
                for (int ceil : {0, 12, 17, 64}) {
                    int a[6], b[6];
                    lkb::alloc_rows(ms, vs, kb, n, 64, a, ceil);
                    lkb::alloc_rows_ev(nullptr, ms, vs, kb, n, 64, b, ceil, 0.3, 0.38);
                    for (int i = 0; i < n; i++) EXPECT(a[i] == b[i]);
                    std::vector<int> none((size_t)n * lkb::ev_max, -1);  // no history anywhere: still today's plan
                    lkb::alloc_rows_ev(none.data(), ms, vs, kb, n, 64, b, ceil, 0.3, 0.38);
                    for (int i = 0; i < n; i++) EXPECT(a[i] == b[i]);
                    std::vector<int> flat((size_t)n * lkb::ev_max, 65536);  // survival 1: the penalty alone
                    const int s = lkb::alloc_rows_ev(flat.data(), ms, vs, kb, n, 64, b, ceil, 0.3, 0.38);
                    int t = 0;
                    for (int i = 0; i < n; i++) {
                        t += b[i];
                        EXPECT(b[i] >= kb + 1);
                        const int hi = std::min(1 + std::max(0, ms[i]), ceil > 0 ? ceil : 64);
                        if (hi > kb + 1) EXPECT(b[i] <= hi);
                        if (ceil > kb + 1) EXPECT(b[i] <= ceil);
                    }
                    EXPECT(t == s && t <= 64);
                }
    }
    // [evrows2] the interior maximum: a segment whose chain dies at draft 6 buys exactly drafts 3..5; rows stay
    // unspent although maxm allows them, and today's plan would have spent the whole 64
    {
        const int ms[2] = {40, 40}, vs[2] = {40, 40};
        std::vector<int> sv((size_t)2 * lkb::ev_max, 0);
        for (int d = 1; d < lkb::ev_max; d++) {
            sv[d] = d <= 5 ? 65536 : 0;                 // segment 0 dies at draft 6
            sv[lkb::ev_max + d] = d <= 8 ? 65536 : 0;   // segment 1 dies at draft 9
        }
        int out[2] = {0, 0};
        const int sum = lkb::alloc_rows_ev(sv.data(), ms, vs, 2, 2, 64, out, 0, 0.3, 0.38);
        EXPECT(out[0] == 6 && out[1] == 9 && sum == 15);  // 3 base rows + the surviving drafts, then stop
        EXPECT(sum < 64);                                 // the interior maximum: rows stay unspent
        int today[2];
        EXPECT(lkb::alloc_rows(ms, vs, 2, 2, 64, today, 0) == 64);
        EXPECT(today[0] > 6 && today[1] > 9);
        // the cost threshold: S = 0.20 is worth a row at lambda 0.3 (0.20 > 0.114) but not at 0.6 (0.20 < 0.228)
        const int m1[1] = {40}, v1[1] = {40};
        int o1[1] = {0};
        std::vector<int> low((size_t)lkb::ev_max, (int)(0.20 * 65536));
        EXPECT(lkb::alloc_rows_ev(low.data(), m1, v1, 2, 1, 64, o1, 0, 0.6, 0.38) == 3);   // base only
        EXPECT(lkb::alloc_rows_ev(low.data(), m1, v1, 2, 1, 64, o1, 0, 0.3, 0.38) == 41);  // 3 + 38 room
        // more lambda (or a dearer stage) never buys more rows
        std::vector<int> g((size_t)2 * lkb::ev_max, 0);
        for (int d = 1; d < lkb::ev_max; d++) {
            const int x = d <= 4 ? 65536 : d <= 8 ? 49152 : d <= 16 ? 32768 : 16384;
            g[d] = g[lkb::ev_max + d] = x;
        }
        int prev = 1 << 30;
        for (double lam : {0.0, 0.1, 0.3, 0.6, 1.0, 1.5}) {
            const int s = lkb::alloc_rows_ev(g.data(), ms, vs, 2, 2, 64, out, 0, lam, 0.38);
            EXPECT(s <= prev);
            prev = s;
        }
        // the same lambda with a dearer row c_row also never buys more
        prev = 1 << 30;
        for (double c : {0.05, 0.20, 0.38, 0.80, 1.60}) {
            const int s = lkb::alloc_rows_ev(g.data(), ms, vs, 2, 2, 64, out, 0, 0.6, c);
            EXPECT(s <= prev);
            prev = s;
        }
    }

    if (fails) return 1;
    printf("lk_budget_unit: ok\n");
    return 0;
}
