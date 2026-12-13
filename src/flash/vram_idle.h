#pragma once
#include <algorithm>
#include <cstddef>

namespace qe_vidle {

struct Rule {
    double hold_s = 2.0;
    size_t step = (size_t)128 << 20;
};

inline size_t regrow_cap(const Rule& r, double now, double last_reclaim, double above_since, long long back) {
    if (back <= 0 || above_since <= 0) return 0;
    const double since = std::max(last_reclaim, above_since);
    if (now - since < r.hold_s) return 0;
    return std::min((size_t)back, r.step);
}

inline bool wanted(size_t free_bytes, size_t low, size_t given_back) {
    return free_bytes < low || given_back > 0;
}

}  // namespace qe_vidle
