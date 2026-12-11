#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/lk_shadow.h"

static std::map<std::string, std::string> parse_args(int argc, char** argv, int from) {
    std::map<std::string, std::string> m;
    for (int i = from; i < argc; i++) {
        std::string s = argv[i];
        if (s.rfind("--", 0) != 0) continue;
        const auto e = s.find('=');
        if (e == std::string::npos) m[s.substr(2)] = "1";
        else m[s.substr(2, e - 2)] = s.substr(e + 1);
    }
    return m;
}

static double num(const std::map<std::string, std::string>& m, const char* k, double d) {
    const auto it = m.find(k);
    return it == m.end() ? d : atof(it->second.c_str());
}

static std::string str(const std::map<std::string, std::string>& m, const char* k, const char* d) {
    const auto it = m.find(k);
    return it == m.end() ? d : it->second;
}

static std::vector<long> parse_list(const std::string& s) {
    std::vector<long> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) v.push_back(atol(t.c_str()));
    return v;
}

static std::vector<int> read_ints(const std::string& fn) {
    std::ifstream g(fn, std::ios::binary | std::ios::ate);
    if (!g) {
        fprintf(stderr, "cannot read %s\n", fn.c_str());
        exit(2);
    }
    const size_t sz = g.tellg();
    g.seekg(0);
    std::vector<int> v(sz / 4);
    g.read((char*)v.data(), sz);
    return v;
}

static int cmd_replay(const std::map<std::string, std::string>& o) {
    const std::string dir = str(o, "dir", ".");
    std::ifstream f(dir + "/recs.tsv");
    if (!f) {
        fprintf(stderr, "no recs.tsv in %s\n", dir.c_str());
        return 2;
    }
    int ns;
    f >> ns;
    std::vector<long> soff(ns);
    for (auto& x : soff) f >> x;
    struct R { long tm; int s; long cl, rl, ro; };
    std::vector<R> rs;
    for (R r; f >> r.tm >> r.s >> r.cl >> r.rl >> r.ro;) rs.push_back(r);
    const std::vector<int> ctx = read_ints(dir + "/ctx.bin"), rep = read_ints(dir + "/rep.bin");
    lks::Cfg cfg;
    cfg.wins = parse_list(str(o, "wins", "2097152,8388608"));
    cfg.cap = (size_t)num(o, "cap", 10485760);
    lks::Shadow sh(cfg);
    lks::Mtp mtp;
    mtp.p1 = num(o, "p1", 0.78);
    mtp.p2 = num(o, "p2", 0.6);
    lks::Grid g = lks::make_grid(sh.nwin(), (int)num(o, "nrun", 5));
    const int nr = (int)rs.size();
    int first = std::max(0, nr - (int)num(o, "test", 6000));
    if (o.count("hours") && nr > 0) {
        const long cut = rs.back().tm - (long)(num(o, "hours", 24) * 3600000.0);
        first = nr;
        for (int r = 0; r < nr; r++)
            if (rs[r].tm >= cut) {
                first = r;
                break;
            }
    }
    const int rstep = std::max(1, (int)num(o, "rec-step", 2));
    const long ctxcap = (long)num(o, "ctxcap", 120000);
    std::vector<lks::Sample> dense;
    int done = 0;
    for (int r = 0; r < nr; r++) {
        const R& q = rs[r];
        if (r >= first && ((r - first) % rstep) == 0) {
            const long st = std::max(0L, q.cl - ctxcap);
            sh.observe(ctx.data() + soff[q.s] + st, (int)(q.cl - st), rep.data() + q.ro, (int)q.rl, dense);
            lks::grid_add(g, dense, (int)q.rl, (uint64_t)r * 7919ull + 13, mtp);
            done++;
        }
        sh.corpus_add(rep.data() + q.ro, (int)q.rl);
    }
    if (!lks::grid_write(g, str(o, "out", "counters.txt"))) return 2;
    fprintf(stderr, "replies=%d tokens=%.0f\n", done, g.base.tok);
    return 0;
}

struct Row {
    size_t i;
    double gain;
};

static int cmd_tune(const std::map<std::string, std::string>& o) {
    lks::Grid g;
    {
        std::stringstream ss(str(o, "in", "counters.txt"));
        std::string path;
        while (std::getline(ss, path, ',')) {
            lks::Grid one;
            if (!lks::grid_read(path, one)) {
                fprintf(stderr, "cannot read %s\n", path.c_str());
                return 2;
            }
            lks::grid_merge(g, one);
        }
    }
    if (g.set.empty() || g.base.steps <= 0) {
        fprintf(stderr, "no counters\n");
        return 2;
    }
    const double cost = num(o, "cost", 0.04), margin = num(o, "margin", 1.5);
    lks::Setting cur;
    cur.nrun = g.set[0].nrun;
    lks::parse_key(str(o, "cur", "hi=12,lmax=8,mmin=8,cmin=12,win=1"), cur);
    int ci = -1;
    for (size_t i = 0; i < g.set.size(); i++)
        if (lks::key_of(g.set[i]) == lks::key_of(cur)) ci = (int)i;
    if (ci < 0) {
        fprintf(stderr, "current setting %s is not in the grid\n", lks::key_of(cur).c_str());
        return 2;
    }
    std::vector<Row> rows;
    for (size_t i = 0; i < g.set.size(); i++) rows.push_back({i, lks::gain_pct(g.cnt[i], g.base, cost)});
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.gain > b.gain; });
    const double gcur = lks::gain_pct(g.cnt[ci], g.base, cost);
    printf("tokens=%.0f nrun=%d cost/row=%.3f (other columns: 0.016 / 0.06)\n", g.base.tok, cur.nrun, cost);
    printf("current  %-44s gain %+6.2f%%\n", lks::key_of(cur).c_str(), gcur);
    printf("%-3s %-44s %8s %9s %8s %8s %9s %9s\n", "#", "setting", "gain%", "vs cur,pt", "@0.016", "@0.06", "extra/stp", "lk share");
    const int top = (int)num(o, "top", 12);
    for (int i = 0; i < top && i < (int)rows.size(); i++) {
        const lks::Counters& c = g.cnt[rows[i].i];
        printf("%-3d %-44s %+8.2f %+9.2f %+8.2f %+8.2f %9.2f %8.0f%%\n", i + 1, lks::key_of(g.set[rows[i].i]).c_str(), rows[i].gain, rows[i].gain - gcur,
               lks::gain_pct(c, g.base, 0.016), lks::gain_pct(c, g.base, 0.06), c.extra / c.steps, 100 * c.lk / c.steps);
    }
    const Row& best = rows[0];
    const std::string bkey = lks::key_of(g.set[best.i]);
    const bool beats = best.gain - gcur >= margin && bkey != lks::key_of(cur);
    int streak = 0;
    std::string prev_key;
    const std::string state = str(o, "state", "");
    if (!state.empty()) {
        std::ifstream sf(state);
        std::string l;
        if (std::getline(sf, l)) {
            const auto sp = l.find(' ');
            if (sp != std::string::npos) streak = atoi(l.c_str()), prev_key = l.substr(sp + 1);
        }
    }
    const int nstreak = beats ? (prev_key == bkey ? streak + 1 : 1) : 0;
    const int need = (int)num(o, "nights", 2);
    printf("best beats current by %+.2f pt (margin %.1f): %s; same winner in a row: %d of %d\n", best.gain - gcur, margin, beats ? "yes" : "no", nstreak, need);
    if (!state.empty()) {
        std::ofstream sf(state);
        sf << nstreak << " " << (beats ? bkey : std::string("none")) << "\n";
    }
    const std::string envout = str(o, "env-out", "");
    if (!envout.empty()) {
        std::ofstream ef(envout);
        if (beats && nstreak >= need) {
            const lks::Setting& b = g.set[best.i];
            ef << "FLASH_BLK_HI=" << b.hi << "\nFLASH_BLK_LMAX=" << b.lmax << "\nFLASH_BATCH_LK_MIN=" << b.mmin << "\nFLASH_CORPUS_MIN=" << b.cmin << "\n";
            printf("proposal written to %s\n", envout.c_str());
        } else {
            ef << "# no change proposed\n";
            printf("no proposal (not confirmed)\n");
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: lk_tune replay|tune --key=value ...\n");
        return 2;
    }
    const std::string c = argv[1];
    const auto o = parse_args(argc, argv, 2);
    if (c == "replay") return cmd_replay(o);
    if (c == "tune") return cmd_tune(o);
    fprintf(stderr, "unknown command %s\n", c.c_str());
    return 2;
}
