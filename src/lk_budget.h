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

LKB_HD inline int scan_pos(const ScanWin& w, int ring, int jj) {
    return ring > 0 ? (w.start + jj + w.total) % w.total : w.start + jj;
}

// the corpus ring: begin/end wrap the write position; head is the chronological end of the filled part,
// size_word the word the device scan reads (it covers `fill` tokens once the ring has wrapped)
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
    int head(bool = true) const { return wrapped ? pos : fill; }
    int size_word(bool circ = true) const { return wrapped && circ ? fill : 0; }
};

// [pp-lookup] persistent-decoding groups: move one member from the largest group to the smallest while the sizes
// differ by 2 or more (movable(x, gi): x may leave gi now)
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

// the most drafts a segment may take with nrun segments in flight: MAXM rows in all, every other segment keeps kb + 1,
// and a segment takes at most its fair share of what is left ([w64] a 64-draft segment among C others would otherwise
// take the whole budget and leave them k + 1 rows, which the row fit then has to cut back segment by segment)
inline int cap(int maxm, int nrun, int kb) {
    const int n = std::max(1, nrun);
    const int rest = maxm - (n - 1) * (kb + 1) - 1;  // rows left for this segment after the others keep kb + 1
    if (rest <= kb) return kb;
    const int share = (maxm - (n - 1) * (kb + 1)) / n;  // equal split of the rows: n * (share + 1) <= maxm
    return std::max(kb, std::min(rest, n == 1 ? rest : share));
}

// [pp-lookup] the drafts of one segment: the match length, the group's row budget, the room left, the run's first-step
// cap and the quantum (draft counts in steps of q: fewer batch graph shapes); never below kb
inline int draft_rows(int blk, int kb, int cap, int room, int l0cap, int q) {
    int L = std::min(blk, cap);
    if (l0cap > 0) L = std::min(L, l0cap);
    L = std::min(L, room);
    const int qq = std::max(1, q);
    L = L / qq * qq;
    return L <= kb ? kb : L;
}

// [pp-lookup] the long-lookup draft count of a match of `len` tokens: 0 unless the match is long (>= hi) and
// the caller wants more than kb drafts (lmax)
inline int long_pick(int len, int avail, int hi, int lmax, int kb) {
    const bool lng = hi > 0 && len >= hi && lmax > kb;
    const int L = std::min(lng ? lmax : kb, avail);
    return lng && L > kb ? L : 0;
}

// [w64-aimd] the long-lookup window of a slot's next step from the one it just ran: the first long step of a run
// starts at wdef (16), a fully accepted match doubles the window (up to wmax), a partial one halves it (down to wmin);
// wmin/wmax/wdef are clamped (wmin >= 1, wmax >= wmin, wdef held in [wmin, wmax]) so a nonsense env cannot ask for a
// zero or negative window. Why: measured on 2x3090, a cold single request peaks at 16 drafts (2.1x over no lookup)
// while a warm half-repeated history keeps paying past 32, so the width follows the acceptance the slot actually saw -
// and a cold start at wmax = 48 measured 415 tok/s against 679 at a fixed 16, because a partially accepted first step
// halves 48 -> 24 -> 12 -> 8 and the slot then sits below the optimum: hence wdef for the first step.
inline int aimd_width(int last, bool full, int wmin, int wmax, int wdef = 16) {
    const int lo = std::max(1, wmin);                       // a window of at least one draft
    const int hi = std::max(lo, wmax);                      // and never below that floor
    const int L = std::min(std::max(0, last), hi);          // 0 = no long step yet; a negative or huge count stays in range
    if (L == 0) return std::min(hi, std::max(lo, wdef));    // the first long step of a run: wdef, not the maximum
    if (full) return L > hi / 2 ? hi : std::max(lo, 2 * L); // all accepted: double, up to wmax
    return std::max(lo, L / 2);                             // some accepted: halve, down to wmin
}

// [pp-lookup] the rows of a slot's next step from the match the last step found: 0 = the plain k + 1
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

// [pp-lookup] the rows and the row limit of one segment in the step in flight: the caller's rows when it asked for
// them, never more than it can still accept, never fewer than k + 1
struct SegRows { int rows, lim; };

inline SegRows seg_rows(int want_rows, int rem, int k, int maxp) {
    const int r0 = want_rows > 0 ? want_rows : k + 1;
    const int remcap = rem > 0 ? rem - 1 : (1 << 20);
    const int cr = std::max(std::min(r0, std::min(maxp, remcap + 1)), k + 1);
    return {cr, std::min(cr - 1, remcap)};
}

// [pp-lookup] per-slot bookkeeping after one persistent step of a slot: pos, inflight, rem, stop/park; live updates
// the rows of the next step from the match this step found (FLASH_PP_ROWSLIVE), persist keeps the caller's rows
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
    if ((int)b.steps.size() >= b.ahead || (int)b.toks.size() + nr > 128) {
        b.park = true;
        parks++;
    }
}

// the rows of all segments within MAXM: the longest ones shrink first, down to kb + 1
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
