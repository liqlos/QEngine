#include <algorithm>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
#include "flash/kv_evict.h"

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { fails++; fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); } } while (0)

struct State { int pos = 0; int kind = 3; };
struct Seg { int t0 = 0; };
struct Conv { std::vector<std::shared_ptr<Seg>> segs; std::vector<std::shared_ptr<State>> ck; std::shared_ptr<State> end; int kv_n = 0; std::vector<int> toks; };

static std::shared_ptr<State> mk(int pos, int kind) {
    auto s = std::make_shared<State>();
    s->pos = pos;
    s->kind = kind;
    return s;
}

int main() {
    std::mt19937 rng(12345);
    const int kinds[] = {1, 2, 3, 4, 5, 6, 7};
    long adds = 0, lows = 0;
    for (int round = 0; round < 3000; round++) {
        Conv c;
        const int keep = 1 + rng() % 8;
        const int keep8 = rng() % 3;
        int pos = 100;
        for (int t = 0; t < 200; t++) {
            const int kind = (keep8 > 0 && rng() % 9 == 0) ? 8 : kinds[rng() % 7];
            pos += (kind == 5) ? (int)(rng() % 3000) - 1500 : 1 + (int)(rng() % 900);
            if (pos < 1) pos = 1;
            kve::add_ck(c, mk(pos, kind), keep, keep8);
            adds++;
            int others = 0, k8 = 0;
            for (const auto& x : c.ck) (x->kind == 8 ? k8 : others)++;
            EXPECT(others <= keep);
            EXPECT(k8 <= keep8);
            std::vector<int> ps;
            for (const auto& x : c.ck) ps.push_back(x->pos);
            std::sort(ps.begin(), ps.end());
            EXPECT(std::adjacent_find(ps.begin(), ps.end()) == ps.end());
            if (!c.ck.empty()) lows++;
        }
    }
    {
        Conv c;
        kve::add_ck(c, mk(50, 1), 3);
        kve::add_ck(c, mk(3000, 5), 3);
        for (int t = 1; t <= 500; t++) kve::add_ck(c, mk(10000 + 300 * t, 7), 3);
        int five = 0;
        for (const auto& x : c.ck) five += x->kind == 5;
        EXPECT(five == 1);
        EXPECT((int)c.ck.size() <= 3);
        for (int t = 1; t <= 50; t++) {
            kve::add_ck(c, mk(3000 + t, 5), 3);
            kve::add_ck(c, mk(200000 + 400 * t, 4), 3);
        }
        EXPECT((int)c.ck.size() <= 3);
        for (int on = 0; on < 2; on++) {
            kve::sw::protect_div = on;
            Conv o;
            for (auto st : {mk(5000, 1), mk(3000, 5), mk(20000, 4), mk(30000, 4)}) kve::add_ck(o, st, 3);
            int five = 0;
            for (const auto& x : o.ck) five += x->kind == 5;
            EXPECT((int)o.ck.size() <= 3);
            EXPECT(five == on);
        }
        kve::sw::protect_div = true;
        Conv d;
        kve::add_ck(d, mk(3000, 5), 1);
        kve::add_ck(d, mk(9000, 3), 1);
        EXPECT(d.ck.size() == 1);
    }
    {
        Conv c;
        c.end = mk(80, 6);
        c.kv_n = 80;
        EXPECT(kve::end_usable(c, 80) && kve::end_usable(c, 500));
        EXPECT(!kve::end_usable(c, 79));
        c.kv_n = 79;
        EXPECT(!kve::end_usable(c, 500));
        kve::cut(c, 60);
        EXPECT(!c.end && !kve::end_usable(c, 500));
    }
    if (fails) return 1;
    printf("add_ck_prop_unit: ok (%ld adds)\n", adds);
    return 0;
}
