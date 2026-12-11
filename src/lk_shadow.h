#pragma once
#include <algorithm>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "lk_budget.h"

namespace lks {

constexpr int kMaxLen = 32;
constexpr int kMaxWin = 4;
constexpr uint32_t kNil = 0xffffffffu;

struct Cand {
    uint8_t len = 0, avail = 0, agree = 0;
};

struct Sample {
    Cand h;
    Cand c[kMaxWin];
};

inline uint32_t hash4(const int* p) {
    uint64_t h = (uint64_t)(uint32_t)p[0] * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)(uint32_t)p[1] * 0xC2B2AE3D27D4EB4Full;
    h ^= (uint64_t)(uint32_t)p[2] * 0x165667B19E3779F9ull;
    h ^= (uint64_t)(uint32_t)p[3] * 0x27D4EB2F165667C5ull;
    return (uint32_t)(h >> 32);
}

struct Index {
    std::vector<uint32_t> head, prev;
    uint32_t mask;
    explicit Index(int bits) : head((size_t)1 << bits, kNil), mask((uint32_t)(((uint64_t)1 << bits) - 1)) {}
    void clear() {
        std::fill(head.begin(), head.end(), kNil);
        prev.clear();
    }
    void add(const std::vector<int>& a, size_t i) {
        if (prev.size() <= i) prev.resize(std::max(prev.size() * 2, i + 1024), kNil);
        if (i < 3 || a[i] < 0 || a[i - 1] < 0 || a[i - 2] < 0 || a[i - 3] < 0) {
            prev[i] = kNil;
            return;
        }
        const uint32_t h = hash4(&a[i - 3]) & mask;
        prev[i] = head[h];
        head[h] = (uint32_t)i;
    }
};

inline int agree_len(const int* cont, int avail, const int* y, int ny) {
    int a = 0;
    while (a < avail && a < ny && cont[a] == y[a]) a++;
    return a;
}

inline void walk(const std::vector<int>& a, const Index& ix, const int* q, long n, long lo_hi_ex, const long* los, int nlos,
                 bool need_cont, int visit_cap, const int* y, int ny, Cand* out) {
    for (int w = 0; w < nlos; w++) out[w] = Cand();
    if (n < 4) return;
    uint32_t j = ix.head[hash4(q + n - 4) & ix.mask];
    int vis = 0;
    long bestj[kMaxWin];
    int bestl[kMaxWin];
    for (int w = 0; w < nlos; w++) bestj[w] = -1, bestl[w] = 0;
    const long lo_min = *std::min_element(los, los + nlos);
    while (j != kNil && vis < visit_cap) {
        if ((long)j < lo_min) break;
        if ((long)j < lo_hi_ex) {
            if (!need_cont || (long)j + 1 < (long)a.size()) {
                if (!need_cont || a[j + 1] >= 0) {
                    vis++;
                    int s = 0;
                    while (s < kMaxLen && (long)j - s >= 0 && n - 1 - s >= 0 && a[j - s] == q[n - 1 - s]) s++;
                    for (int w = 0; w < nlos; w++)
                        if ((long)j >= los[w] && s > bestl[w]) bestl[w] = s, bestj[w] = (long)j;
                }
            }
        }
        j = ix.prev[j];
    }
    for (int w = 0; w < nlos; w++) {
        if (bestj[w] < 0) continue;
        const long jj = bestj[w];
        int avail = 0;
        if (need_cont) {
            while (avail < kMaxLen && jj + 1 + avail < (long)a.size() && a[jj + 1 + avail] >= 0) avail++;
        } else {
            avail = (int)std::min<long>(kMaxLen, n - 1 - jj);
        }
        out[w].len = (uint8_t)bestl[w];
        out[w].avail = (uint8_t)avail;
        out[w].agree = (uint8_t)agree_len(a.data() + jj + 1, avail, y, ny);
    }
}

struct Cfg {
    size_t cap = (size_t)10 << 20;
    std::vector<long> wins = {(long)1 << 21, (long)1 << 23};
    int visit_cap = 20000;
    int idx_bits = 24;
    int hist_cap = 120000;
};

class Shadow {
  public:
    explicit Shadow(const Cfg& c) : cfg_(c), cix_(c.idx_bits) {
        corpus_.reserve(std::min<size_t>(c.cap + 1024, (size_t)1 << 20));
        corpus_.push_back(-1);
        cix_.add(corpus_, 0);
    }
    int nwin() const { return (int)std::min<size_t>(cfg_.wins.size(), kMaxWin); }
    size_t corpus_size() const { return corpus_.size(); }

    void corpus_add(const int* ids, int n) {
        if (n <= 0) return;
        if (corpus_.size() + (size_t)n + 1 > cfg_.cap) {
            const size_t drop = corpus_.size() / 2;
            corpus_.erase(corpus_.begin(), corpus_.begin() + drop);
            cix_.clear();
            for (size_t i = 0; i < corpus_.size(); i++) cix_.add(corpus_, i);
        }
        for (int i = 0; i < n; i++) {
            corpus_.push_back(ids[i]);
            cix_.add(corpus_, corpus_.size() - 1);
        }
        corpus_.push_back(-1);
        cix_.add(corpus_, corpus_.size() - 1);
    }

    void observe(const int* prompt, int np, const int* reply, int nr, std::vector<Sample>& dense) {
        dense.assign(std::max(0, nr), Sample());
        if (nr < 8) return;
        const int p0 = std::max(0, np - cfg_.hist_cap);
        std::vector<int> a(prompt + p0, prompt + np);
        a.reserve(a.size() + nr + 8);
        Index hix(22);
        for (size_t i = 0; i < a.size(); i++) hix.add(a, i);
        int fed = 0;
        const long clen = (long)corpus_.size();
        long los[kMaxWin];
        const int nw = nwin();
        for (int w = 0; w < nw; w++) los[w] = cfg_.wins[w] > 0 ? std::max(0L, clen - cfg_.wins[w]) : 0;
        for (int t = 1; t < nr; t++) {
            while (fed < t) {
                a.push_back(reply[fed++]);
                hix.add(a, a.size() - 1);
            }
            const long n = (long)a.size();
            Sample& s = dense[t];
            const long zero = 0;
            walk(a, hix, a.data(), n, n - 1, &zero, 1, false, cfg_.visit_cap, reply + t, nr - t, &s.h);
            Cand cc[kMaxWin];
            walk(corpus_, cix_, a.data(), n, clen, los, nw, true, cfg_.visit_cap, reply + t, nr - t, cc);
            for (int w = 0; w < nw; w++) s.c[w] = cc[w];
        }
    }

  private:
    Cfg cfg_;
    std::vector<int> corpus_;
    Index cix_;
};

struct Setting {
    int mmin = 8, cmin = 12, hi = 12, lmax = 8, kb = 2, win = 1, nrun = 5, q = 4, maxm = 32;
};

inline std::string key_of(const Setting& s) {
    char b[96];
    snprintf(b, sizeof b, "hi=%d,lmax=%d,mmin=%d,cmin=%d,win=%d", s.hi, s.lmax, s.mmin, s.cmin, s.win);
    return b;
}

inline bool parse_key(const std::string& spec, Setting& s) {
    size_t p = 0;
    bool any = false;
    while (p < spec.size()) {
        size_t e = spec.find(',', p);
        if (e == std::string::npos) e = spec.size();
        const std::string t = spec.substr(p, e - p);
        const size_t q = t.find('=');
        if (q != std::string::npos) {
            const std::string k = t.substr(0, q);
            const int v = atoi(t.c_str() + q + 1);
            if (k == "hi") s.hi = v, any = true;
            else if (k == "lmax") s.lmax = v, any = true;
            else if (k == "mmin") s.mmin = v, any = true;
            else if (k == "cmin") s.cmin = v, any = true;
            else if (k == "win") s.win = v, any = true;
        }
        p = e + 1;
    }
    return any;
}

struct Counters {
    double tok = 0, steps = 0, extra = 0, lk = 0, offered = 0, accepted = 0;
    void add(const Counters& o) {
        tok += o.tok, steps += o.steps, extra += o.extra, lk += o.lk, offered += o.offered, accepted += o.accepted;
    }
    double time(double cost) const { return steps + cost * extra; }
    double throughput(double cost) const { return time(cost) > 0 ? tok / time(cost) : 0.0; }
};

struct Mtp {
    double p1 = 0.78, p2 = 0.6;
    double mean() const { return 1.0 + p1 + p1 * p2; }
};

inline double unit_rand(uint64_t a, uint64_t b) {
    uint64_t z = a * 0x9E3779B97F4A7C15ull + b * 0xBF58476D1CE4E5B9ull;
    z ^= z >> 31;
    z *= 0x94D049BB133111EBull;
    z ^= z >> 29;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

inline Counters walk_reply(const std::vector<Sample>& dense, int nr, uint64_t seed, const Setting& st, const Mtp& mtp, bool no_lookup = false) {
    Counters c;
    const int cap = lkb::cap(st.maxm, st.nrun, st.kb);
    long t = 1;
    while (t < nr) {
        const Sample& s = dense[t];
        const Cand& h = s.h;
        const Cand& cd = s.c[std::min(st.win, kMaxWin - 1)];
        const Cand& b = (cd.len > h.len && cd.len >= st.cmin) ? cd : h;
        long adv;
        if (!no_lookup && b.len >= st.mmin && b.len >= 4) {
            const int blk = lkb::long_pick(b.len, b.avail, st.hi, st.lmax, st.kb);
            int d = std::min<int>(st.kb, b.avail);
            if (blk > st.kb) d = lkb::draft_rows(blk, st.kb, cap, INT_MAX, 0, st.q);
            d = std::min<int>(d, b.avail);
            const int a = std::min<int>(d, b.agree);
            const int rows = 1 + std::max(d, st.kb);
            c.lk += 1, c.offered += d, c.accepted += a;
            c.extra += std::max(0, rows - (st.kb + 1));
            adv = 1 + a;
        } else {
            int x = 0;
            const double u = unit_rand(seed, (uint64_t)t);
            if (u < mtp.p1) {
                x = 1;
                if (unit_rand(seed ^ 0xD6E8FEB86659FD93ull, (uint64_t)t) < mtp.p2) x = 2;
            }
            adv = 1 + x;
        }
        if (t + adv > nr) adv = nr - t;
        c.tok += (double)adv;
        c.steps += 1;
        t += adv;
    }
    return c;
}

struct Grid {
    std::vector<Setting> set;
    std::vector<Counters> cnt;
    Counters base;
    Counters& at(size_t i) { return cnt[i]; }
};

inline Grid make_grid(int nw, int nrun) {
    Grid g;
    const int his[] = {0, 8, 12, 16}, lms[] = {8, 12, 16}, mms[] = {8, 12}, cms[] = {8, 12, 16};
    for (int hi : his)
        for (int lm : lms) {
            if (hi == 0 && lm != lms[0]) continue;
            for (int mm : mms)
                for (int cm : cms)
                    for (int w = 0; w < nw; w++) {
                        Setting s;
                        s.hi = hi, s.lmax = lm, s.mmin = mm, s.cmin = cm, s.win = w, s.nrun = nrun;
                        g.set.push_back(s);
                    }
        }
    g.cnt.assign(g.set.size(), Counters());
    return g;
}

inline void grid_add(Grid& g, const std::vector<Sample>& dense, int nr, uint64_t seed, const Mtp& mtp) {
    if (nr < 8) return;
    for (size_t i = 0; i < g.set.size(); i++) g.cnt[i].add(walk_reply(dense, nr, seed, g.set[i], mtp));
    Setting any;
    g.base.add(walk_reply(dense, nr, seed, any, mtp, true));
}

inline double gain_pct(const Counters& c, const Counters& base, double cost) {
    const double b = base.throughput(0.0), t = c.throughput(cost);
    return b > 0 && t > 0 ? 100.0 * (t / b - 1.0) : 0.0;
}

inline bool grid_write(const Grid& g, const std::string& path) {
    const std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "w");
    if (!f) return false;
    fprintf(f, "base tok=%.0f steps=%.0f\n", g.base.tok, g.base.steps);
    for (size_t i = 0; i < g.set.size(); i++) {
        const Counters& c = g.cnt[i];
        fprintf(f, "%s tok=%.0f steps=%.0f extra=%.0f lk=%.0f off=%.0f acc=%.0f nrun=%d\n", key_of(g.set[i]).c_str(), c.tok, c.steps, c.extra, c.lk,
                c.offered, c.accepted, g.set[i].nrun);
    }
    fclose(f);
    return rename(tmp.c_str(), path.c_str()) == 0;
}

inline bool grid_read(const std::string& path, Grid& g) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return false;
    char line[512];
    g = Grid();
    while (fgets(line, sizeof line, f)) {
        std::string l = line;
        const size_t sp = l.find(' ');
        if (sp == std::string::npos) continue;
        const std::string k = l.substr(0, sp);
        Counters c;
        double nrun = 5;
        auto get = [&](const char* name, double& v) {
            const size_t p = l.find(std::string(" ") + name + "=");
            if (p != std::string::npos) v = atof(l.c_str() + p + strlen(name) + 2);
        };
        get("tok", c.tok), get("steps", c.steps), get("extra", c.extra), get("lk", c.lk), get("off", c.offered), get("acc", c.accepted), get("nrun", nrun);
        if (k == "base") {
            g.base = c;
            continue;
        }
        Setting s;
        if (!parse_key(k, s)) continue;
        s.nrun = (int)nrun;
        g.set.push_back(s);
        g.cnt.push_back(c);
    }
    fclose(f);
    return !g.set.empty();
}

inline void grid_merge(Grid& dst, const Grid& src) {
    if (dst.set.empty()) {
        dst = src;
        return;
    }
    dst.base.add(src.base);
    for (size_t i = 0; i < src.set.size(); i++)
        for (size_t j = 0; j < dst.set.size(); j++)
            if (key_of(dst.set[j]) == key_of(src.set[i]) && dst.set[j].nrun == src.set[i].nrun) {
                dst.cnt[j].add(src.cnt[i]);
                break;
            }
}

class AsyncShadow {
  public:
    AsyncShadow(const Cfg& c, const std::string& path, int nrun, double cost, const Mtp& mtp)
        : sh_(c), grid_(make_grid(std::min<size_t>(c.wins.size(), kMaxWin), nrun)), path_(path), nrun_(nrun), cost_(cost), mtp_(mtp),
          th_([this] { loop(); }) {}
    ~AsyncShadow() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    void add_corpus(const int* ids, int n) {
        Job j;
        j.kind = 0;
        j.reply.assign(ids, ids + n);
        push(std::move(j), false);
    }
    void observe(const int* prompt, int np, const int* reply, int nr) {
        Job j;
        j.kind = 1;
        j.prompt.assign(prompt, prompt + np);
        j.reply.assign(reply, reply + nr);
        push(std::move(j), true);
    }

  private:
    struct Job {
        int kind = 0;
        std::vector<int> prompt, reply;
    };
    void push(Job&& j, bool droppable) {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (droppable && pend_obs_ >= 8) {
                dropped_++;
                return;
            }
            if (j.kind == 1) pend_obs_++;
            q_.push_back(std::move(j));
        }
        cv_.notify_one();
    }
    void loop() {
        std::vector<Sample> dense;
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [this] { return stop_ || !q_.empty(); });
                if (q_.empty()) break;
                j = std::move(q_.front());
                q_.pop_front();
                if (j.kind == 1) pend_obs_--;
            }
            if (j.kind == 0) {
                sh_.corpus_add(j.reply.data(), (int)j.reply.size());
                continue;
            }
            const int nr = (int)j.reply.size();
            sh_.observe(j.prompt.data(), (int)j.prompt.size(), j.reply.data(), nr, dense);
            const uint64_t seed = (uint64_t)(nr > 0 ? j.reply[0] : 0) * 1000003ull + (uint64_t)nr + reqs_;
            grid_add(grid_, dense, nr, seed, mtp_);
            reqs_++;
            if (!path_.empty() && reqs_ % 10 == 0) grid_write(grid_, path_);
            if (reqs_ % 25 == 0) log_summary();
        }
        if (!path_.empty()) grid_write(grid_, path_);
    }
    void log_summary() {
        fprintf(stderr, "[lkshadow] reqs=%llu corpus=%zu dropped=%llu tok=%.0f", (unsigned long long)reqs_, sh_.corpus_size(), (unsigned long long)dropped_,
                grid_.base.tok);
        const struct {
            const char* n;
            const char* k;
        } pr[] = {{"hi0", "hi=0,lmax=8,mmin=8,cmin=12,win=1"},
                  {"hi12/l8", "hi=12,lmax=8,mmin=8,cmin=12,win=1"},
                  {"hi12/l16", "hi=12,lmax=16,mmin=8,cmin=12,win=1"},
                  {"hi8/l16", "hi=8,lmax=16,mmin=8,cmin=12,win=1"},
                  {"hi16/l16", "hi=16,lmax=16,mmin=8,cmin=12,win=1"}};
        double best = -1e9;
        std::string bk;
        for (size_t i = 0; i < grid_.set.size(); i++) {
            const double gn = gain_pct(grid_.cnt[i], grid_.base, cost_);
            if (gn > best) best = gn, bk = key_of(grid_.set[i]);
        }
        for (const auto& p : pr)
            for (size_t i = 0; i < grid_.set.size(); i++)
                if (key_of(grid_.set[i]) == p.k) fprintf(stderr, " %s=%+.1f%%", p.n, gain_pct(grid_.cnt[i], grid_.base, cost_));
        fprintf(stderr, " best=%s %+.1f%% (nrun=%d cost=%.3f)\n", bk.c_str(), best, nrun_, cost_);
    }
    Shadow sh_;
    Grid grid_;
    std::string path_;
    int nrun_;
    double cost_;
    Mtp mtp_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    int pend_obs_ = 0;
    bool stop_ = false;
    unsigned long long reqs_ = 0, dropped_ = 0;
    std::thread th_;
};

}
