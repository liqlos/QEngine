#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/lk_shadow.h"

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static std::vector<int> seq(int start, int n) {
    std::vector<int> v;
    for (int i = 0; i < n; i++) v.push_back(start + i);
    return v;
}

int main() {
    {
        lks::Cfg cfg;
        cfg.wins = {40, 0};
        cfg.idx_bits = 16;
        lks::Shadow sh(cfg);
        std::vector<int> old = seq(1000, 40);
        sh.corpus_add(old.data(), (int)old.size());
        std::vector<int> pad = seq(5000, 50);
        sh.corpus_add(pad.data(), (int)pad.size());
        std::vector<int> prompt = seq(100, 20);
        std::vector<int> reply = seq(1000, 40);
        std::vector<lks::Sample> d;
        sh.observe(prompt.data(), (int)prompt.size(), reply.data(), (int)reply.size(), d);
        EXPECT((int)d.size() == 40);
        bool saw_full = false;
        for (int t = 1; t < 40; t++) {
            const lks::Sample& s = d[t];
            if (s.c[1].len >= 8) {
                saw_full = true;
                EXPECT(s.c[1].agree == s.c[1].avail);
                EXPECT(s.c[1].avail >= 1);
            }
            EXPECT(s.c[0].len == 0);
            EXPECT(s.h.len == 0);
        }
        EXPECT(saw_full);
    }
    {
        lks::Cfg cfg;
        cfg.wins = {0};
        cfg.idx_bits = 16;
        lks::Shadow sh(cfg);
        std::vector<int> base = seq(2000, 30);
        std::vector<int> prompt = base;
        prompt.insert(prompt.end(), {7, 8, 9});
        prompt.insert(prompt.end(), base.begin(), base.begin() + 12);
        std::vector<int> reply(base.begin() + 12, base.end());
        std::vector<lks::Sample> d;
        sh.observe(prompt.data(), (int)prompt.size(), reply.data(), (int)reply.size(), d);
        EXPECT(d.size() == reply.size());
        EXPECT(d[1].h.len >= 12);
        EXPECT(d[1].h.agree >= 15);
    }
    {
        const int nr = 200;
        std::vector<lks::Sample> d(nr);
        for (int t = 1; t < nr; t++) d[t].c[1] = {20, (uint8_t)std::min(32, nr - 1 - t), (uint8_t)std::min(32, nr - 1 - t)};
        lks::Mtp mtp;
        lks::Setting st;
        st.hi = 12, st.lmax = 16, st.nrun = 5;
        const lks::Counters c = lks::walk_reply(d, nr, 1, st, mtp);
        const lks::Counters off = lks::walk_reply(d, nr, 1, st, mtp, true);
        EXPECT(c.tok == nr - 1 && off.tok == nr - 1);
        EXPECT(c.steps < off.steps);  // [w64] (was off.steps / 3 under the greedy row budget)
        EXPECT(c.extra > 0);
        EXPECT(lks::gain_pct(c, off, 0.04) > 10.0);  // [w64] (was 100.0: nrun = 5 now caps the drafts at 4)
        lks::Setting st8 = st;
        st8.nrun = 8;
        const lks::Counters c8 = lks::walk_reply(d, nr, 1, st8, mtp);
        EXPECT(c8.steps > c.steps);
        st.hi = 0;
        const lks::Counters c0 = lks::walk_reply(d, nr, 1, st, mtp);
        EXPECT(c0.extra == 0);
        EXPECT(c0.steps > c.steps);
        lks::Setting hi;
        hi.mmin = 40;
        const lks::Counters cn = lks::walk_reply(d, nr, 1, hi, mtp);
        EXPECT(cn.lk == 0);
        EXPECT(std::abs(cn.steps - off.steps) < 1e-9);
    }
    {
        lks::Grid g = lks::make_grid(2, 5);
        EXPECT(g.set.size() > 50);
        std::vector<lks::Sample> d(100);
        for (int t = 1; t < 100; t++) d[t].h = {16, 30, 30};
        lks::grid_add(g, d, 100, 5, lks::Mtp());
        const std::string path = "/tmp/lk_shadow_unit_counters.txt";
        EXPECT(lks::grid_write(g, path));
        lks::Grid r;
        EXPECT(lks::grid_read(path, r));
        EXPECT(r.set.size() == g.set.size());
        EXPECT(r.base.tok == g.base.tok);
        lks::Grid m = r;
        lks::grid_merge(m, g);
        EXPECT(m.base.tok == 2 * g.base.tok);
        double s1 = 0, s2 = 0;
        for (size_t i = 0; i < g.set.size(); i++) s1 += g.cnt[i].tok, s2 += m.cnt[i].tok;
        EXPECT(std::abs(s2 - 2 * s1) < 1e-6);
        lks::Setting p;
        EXPECT(lks::parse_key(lks::key_of(g.set[3]), p));
        EXPECT(lks::key_of(p) == lks::key_of(g.set[3]));
        remove(path.c_str());
    }
    {
        const std::string path = "/tmp/lk_shadow_unit_async.txt";
        remove(path.c_str());
        lks::Cfg cfg;
        cfg.wins = {1000, 0};
        cfg.idx_bits = 16;
        {
            lks::AsyncShadow as(cfg, path, 5, 0.04, lks::Mtp());
            std::vector<int> a = seq(100, 60);
            as.add_corpus(a.data(), (int)a.size());
            std::vector<int> prompt = seq(9000, 30);
            as.observe(prompt.data(), (int)prompt.size(), a.data(), (int)a.size());
            as.observe(prompt.data(), (int)prompt.size(), a.data(), 3);
        }
        lks::Grid g;
        EXPECT(lks::grid_read(path, g));
        EXPECT(g.base.tok == 59);
        bool lookup_won = false;
        for (size_t i = 0; i < g.set.size(); i++)
            if (g.cnt[i].lk > 0) lookup_won = true;
        EXPECT(lookup_won);
        remove(path.c_str());
    }
    if (fails) return 1;
    printf("lk_shadow_unit: ok\n");
    return 0;
}
