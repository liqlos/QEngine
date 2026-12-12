#pragma once
#include <algorithm>
#include <climits>
#include <vector>

#ifdef __CUDACC__
#define LKB_HD __host__ __device__
#else
#define LKB_HD
#endif

namespace lkb {

struct ScanWin { int nc, start, total; bool ok; };

LKB_HD inline ScanWin scan_win(int nc_all, int ring, int scan_cap) {
    const int total = ring > 0 ? ring : nc_all;
    if (nc_all < 2 || total < 2) return {0, 0, total, false};
    const int nc = (scan_cap > 0 && total > scan_cap) ? scan_cap : total;
    return {nc, nc_all - nc, total, true};
}

struct Ring {
    int cap = 0, pos = 0, fill = 0;
    bool wrapped = false;
    int begin(int n) {
        if (pos + n + 1 > cap) pos = 0, wrapped = true;
        return pos;
    }
    void end(int n) {
        pos += n + 1;
        fill = std::max(fill, pos);
    }
    int head(bool circ = true) const { return wrapped && circ ? pos : fill; }
    int size_word(bool circ = true) const { return wrapped && circ ? fill : 0; }
};

LKB_HD inline int scan_pos(const ScanWin& w, int ring, int jj) {
    return ring > 0 ? (w.start + jj + w.total) % w.total : w.start + jj;
}

template <class Mem, class Movable, class OnMove>
inline int rebalance(int gm, Mem mem, Movable movable, OnMove on_move) {
    int moves = 0;
    while (gm > 1) {
        int big = 0, small = 0;
        for (int gi = 1; gi < gm; gi++) {
            if (mem(gi).size() > mem(big).size()) big = gi;
            if (mem(gi).size() < mem(small).size()) small = gi;
        }
        if (mem(big).size() < mem(small).size() + 2) break;
        int pick = -1;
        for (int x : mem(big))
            if (movable(x, big)) pick = x;
        if (pick < 0) break;
        std::vector<int>& gb = mem(big);
        gb.erase(std::remove(gb.begin(), gb.end(), pick), gb.end());
        mem(small).push_back(pick);
        on_move(pick, small);
        moves++;
    }
    return moves;
}

inline int cap(int maxm, int nrun, int kb) {
    const int n = std::max(1, nrun);
    return std::max(kb, maxm - (n - 1) * (kb + 1) - 1);
}

inline int draft_rows(int blk, int kb, int cap, int room, int l0cap, int q) {
    int L = std::min(blk, cap);
    if (l0cap > 0) L = std::min(L, l0cap);
    L = std::min(L, room);
    const int qq = std::max(1, q);
    L = L / qq * qq;
    return L <= kb ? kb : L;
}

inline int long_pick(int len, int avail, int hi, int lmax, int kb) {
    const bool lng = hi > 0 && len >= hi && lmax > kb;
    const int L = std::min(lng ? lmax : kb, avail);
    return lng && L > kb ? L : 0;
}

inline int live_rows(int blk, int kb, int maxm, int nrun, int rem_after, int room_left, int q) {
    if (blk <= kb) return 0;
    const int L = draft_rows(std::min(blk, cap(maxm, nrun, kb)), kb, 1 << 30, rem_after > 0 ? std::min(rem_after - 1, room_left) : room_left, 0, q);
    return L > kb ? 1 + L : 0;
}

struct LiveSlot {
    int rem = -1, room = 0, pos = 0, rows = 0;
};

inline void live_step(LiveSlot& s, int blk, int c, int kb, int maxm, int nrun, int q) {
    const int rem_after = s.rem >= 0 ? std::max(0, s.rem - c) : -1;
    s.rows = live_rows(blk, kb, maxm, std::max(1, nrun), rem_after, s.room - s.pos - c - 3, q);
}

struct SegRows { int rows, lim; };

inline SegRows seg_rows(int want_rows, int rem, int k, int maxp) {
    const int r0 = want_rows > 0 ? want_rows : k + 1;
    const int remcap = rem > 0 ? rem - 1 : (1 << 20);
    const int cr = std::max(std::min(r0, std::min(maxp, remcap + 1)), k + 1);
    return {cr, std::min(cr - 1, remcap)};
}

template <class S, class C>
inline void bg_after_step(S& b, int c, int blk, bool bad, bool eos, int k, int maxm, int maxp, int nrun, int q, bool live, C& stops, C& parks, bool persist = true) {
    if (!persist && !live) b.rows = 0;
    if (live) {
        LiveSlot ls{b.rem, b.room, b.pos, b.rows};
        live_step(ls, blk, c, k, maxm, nrun, q);
        b.rows = ls.rows;
    }
    b.pos += c;
    b.inflight = false;
    const int nr = std::max(k + 1, std::min(b.rows > 0 ? b.rows : k + 1, maxp));
    if (b.rem >= 0) b.rem = std::max(0, b.rem - c);
    if (bad || eos || b.rem == 0) {
        b.stop = true;
        b.bad |= bad;
        stops++;
    } else if (b.pos + nr + 2 > b.room) {
        b.stop = b.room_stop = true;
        stops++;
    }
    if ((int)b.steps.size() >= b.ahead || (int)b.toks.size() + nr > 64) {
        b.park = true;
        parks++;
    }
}

inline void fit(std::vector<int>& rows, std::vector<int>& lims, int kb, int maxm) {
    int m = 0;
    for (int r : rows) m += r;
    while (m > maxm) {
        const size_t j = std::max_element(rows.begin(), rows.end()) - rows.begin();
        if (rows[j] <= kb + 1) break;
        const int cut = std::min(rows[j] - (kb + 1), m - maxm);
        rows[j] -= cut;
        lims[j] = std::min(lims[j], rows[j] - 1);
        m -= cut;
    }
}

}
