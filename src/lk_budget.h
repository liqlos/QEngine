#pragma once
#include <algorithm>
#include <vector>

namespace lkb {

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
    s.rows = live_rows(blk, kb, maxm, std::max(1, nrun), rem_after, s.room - s.pos - c - 2, q);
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
