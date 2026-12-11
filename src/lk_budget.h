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
