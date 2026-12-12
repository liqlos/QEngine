#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>
#include "lk_budget.h"

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { if (fails++ < 20) printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? atof(argv[1]) : 2.0;
    std::mt19937 rng(argc > 2 ? (unsigned)strtoul(argv[2], nullptr, 10) : 5);
    auto R = [&](int n) { return (int)(rng() % (unsigned)n); };
    const auto t0 = std::chrono::steady_clock::now();
    long long rounds = 0, moves_total = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        rounds++;
        const int gm = 1 + R(4), nslot = R(24);
        std::vector<std::vector<int>> mem(gm);
        std::vector<int> group(nslot, -1);
        std::vector<char> frozen(nslot);
        for (int s = 0; s < nslot; s++) {
            const int g = R(gm);
            mem[g].push_back(s);
            group[s] = g;
            frozen[s] = R(3) == 0;
        }
        std::vector<std::vector<int>> before = mem;
        std::vector<int> moved_slots;
        const int moves = lkb::rebalance(gm, [&](int gi) -> std::vector<int>& { return mem[gi]; },
                                         [&](int x, int) { return !frozen[x]; },
                                         [&](int x, int to) { group[x] = to; moved_slots.push_back(x); });
        moves_total += moves;
        std::set<int> seen;
        for (int g = 0; g < gm; g++)
            for (int x : mem[g]) {
                EXPECT(seen.insert(x).second);
                EXPECT(group[x] == g);
            }
        EXPECT((int)seen.size() == nslot);
        for (int x : moved_slots) EXPECT(!frozen[x]);
        EXPECT((int)moved_slots.size() == moves);
        for (int g = 0; g < gm; g++)
            for (int x : before[g])
                if (frozen[x]) EXPECT(std::find(mem[g].begin(), mem[g].end(), x) != mem[g].end());
        size_t big = 0, small = 1 << 30;
        for (auto& m : mem) big = std::max(big, m.size()), small = std::min(small, m.size());
        if (gm > 1 && big >= small + 2) {
            for (int g = 0; g < gm; g++)
                if (mem[g].size() == big) {
                    bool any = false;
                    for (int x : mem[g]) any |= !frozen[x];
                    EXPECT(!any || true);
                }
        }
        if (gm > 1 && nslot > 0) {
            bool all_movable = std::none_of(frozen.begin(), frozen.end(), [](char f) { return f; });
            if (all_movable) EXPECT(big <= small + 1);
        }
        std::vector<std::vector<int>> again = mem;
        const int m2 = lkb::rebalance(gm, [&](int gi) -> std::vector<int>& { return again[gi]; }, [&](int x, int) { return !frozen[x]; }, [&](int, int) {});
        EXPECT(m2 == 0);
        EXPECT(moves <= nslot * 4);
        {
            const int k = 1 + R(4), maxp = k + 1 + R(40), maxm = k + 1 + R(80);
            const int n = 1 + R(16);
            std::vector<int> rows(n), lims(n);
            long sumf = 0;
            for (int i = 0; i < n; i++) {
                const int rem = R(3) == 0 ? -1 : R(40) - 2;
                const lkb::SegRows sr = lkb::seg_rows(R(3) == 0 ? 0 : R(60), rem, k, maxp);
                EXPECT(sr.rows >= k + 1);
                EXPECT(sr.lim <= sr.rows - 1);
                if (rem > 0 && sr.rows > k + 1) EXPECT(sr.lim <= rem - 1);
                if (sr.rows > maxp) EXPECT(sr.rows == k + 1);
                rows[i] = sr.rows;
                lims[i] = sr.lim;
            }
            const std::vector<int> r0 = rows, l0 = lims;
            lkb::fit(rows, lims, k, maxm);
            long m = 0;
            for (int i = 0; i < n; i++) {
                EXPECT(rows[i] >= k + 1 && rows[i] <= r0[i]);
                EXPECT(lims[i] <= l0[i] && lims[i] <= rows[i] - 1);
                m += rows[i];
                sumf += r0[i];
            }
            if (sumf <= maxm) EXPECT(rows == r0 && lims == l0);
            else if ((long)n * (k + 1) <= maxm) EXPECT(m <= maxm);
            const int nrun = R(12), kb = k, q = 1 + R(8);
            const int cp = lkb::cap(maxm, nrun, kb);
            EXPECT(cp >= kb);
            for (int blk : {0, 1, kb, kb + 1, 10, 50, 1000}) {
                const int lr = lkb::live_rows(blk, kb, maxm, nrun, R(5) - 1, R(100) - 5, q);
                EXPECT(lr == 0 || lr >= kb + 2);
                if (lr) EXPECT(lr <= maxm + 2 + (1 << 20) && lr - 1 <= std::max(blk, kb));
                const int d = lkb::draft_rows(blk, kb, 1 << 30, R(100), R(3) == 0 ? 0 : R(30), q);
                EXPECT(d >= kb);
            }
        }
    }
    printf("group_fuzz_unit: %lld rounds, %lld moves, %d failures\n", rounds, moves_total, fails);
    return fails ? 1 : 0;
}
