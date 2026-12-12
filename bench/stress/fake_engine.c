// A fake engine library for server/engine.py (the ctypes API of server/qe_capi.h): several slots, chunked prefill, batched
// speculative steps, a resident / archived prefix cache, busy refusals, realistic latency. No GPU. The reply of a request is
// one of the scripted token sequences (QE_FAKE_SCRIPTS: a line of comma separated ids per script), picked by the hash of the
// prompt, so identical prompts get identical replies. Steps return 1..4 tokens at random (the MTP), never changing the reply.
//   gcc -O2 -shared -fPIC -pthread -o fake_engine.so bench/stress/fake_engine.c
// env: QE_FAKE_SLOTS (5) QE_FAKE_POOL (400000 tokens) QE_FAKE_MAXCTX (262144) QE_FAKE_PREFILL_TPS (20000)
//      QE_FAKE_STEP_MS (10) QE_FAKE_SLOT_MS (0.6) QE_FAKE_BUSY_PCT (0: percent of starts refused with -4 / -6)
//      QE_FAKE_EOS (248046) QE_FAKE_LOG (file: one line per start / release)
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAXS 16
#define MAXARCH 24

typedef struct { int* t; int n, cap; } Vec;
typedef struct {
    Vec hist;
    int active, pf, pf_pos, pf_total, reused, limit, gen, script, ended, prio, from_arch;
    long long used;
    uint64_t h0;
    double ret;
} Slot;
typedef struct {
    int nslots, max_t, vocab, eos, busy_pct;
    long long pool, tick, corpus_calls, corpus_tokens, starts, refused;
    double prefill_tps, step_ms, slot_ms;
    int nscripts;
    int** scripts;
    int* slen;
    Slot s[MAXS];
    Vec arch[MAXARCH];
    int narch;
    int last_slot, last_reused, last_copied, last_from_arch, cur, nprefill;
    uint64_t rng;
    FILE* log;
    pthread_mutex_t mu;
} E;

static void vset(Vec* v, const int* a, int n) {
    if (n > v->cap) { v->cap = n + 1024; v->t = realloc(v->t, sizeof(int) * v->cap); }
    memcpy(v->t, a, sizeof(int) * n);
    v->n = n;
}
static void vpush(Vec* v, int x) {
    if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 4096; v->t = realloc(v->t, sizeof(int) * v->cap); }
    v->t[v->n++] = x;
}
static uint64_t mix(uint64_t h, uint64_t x) { h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); h *= 0xff51afd7ed558ccdULL; return h ^ (h >> 31); }
static uint64_t rnd(E* e) { e->rng ^= e->rng << 13; e->rng ^= e->rng >> 7; e->rng ^= e->rng << 17; return e->rng; }
static void nap(double ms) {
    if (ms <= 0) return;
    struct timespec ts = {(time_t)(ms / 1000), (long)((ms - 1000.0 * (long)(ms / 1000)) * 1e6)};
    nanosleep(&ts, NULL);
}
static double envd(const char* k, double d) { const char* v = getenv(k); return v && *v ? atof(v) : d; }
static int common(const Vec* a, const int* b, int n) {
    int m = a->n < n ? a->n : n, i = 0;
    while (i < m && a->t[i] == b[i]) i++;
    return i;
}

void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split) {
    (void)model_dir, (void)devices, (void)split;
    E* e = calloc(1, sizeof(E));
    pthread_mutex_init(&e->mu, NULL);
    e->nslots = (int)envd("QE_FAKE_SLOTS", 5);
    if (e->nslots > MAXS) e->nslots = MAXS;
    e->max_t = (int)envd("QE_FAKE_MAXCTX", max_t > 0 ? max_t : 262144);
    e->pool = (long long)envd("QE_FAKE_POOL", 400000);
    e->vocab = 248320;
    e->eos = (int)envd("QE_FAKE_EOS", 248046);
    e->prefill_tps = envd("QE_FAKE_PREFILL_TPS", 20000);
    e->step_ms = envd("QE_FAKE_STEP_MS", 10);
    e->slot_ms = envd("QE_FAKE_SLOT_MS", 0.6);
    e->busy_pct = (int)envd("QE_FAKE_BUSY_PCT", 0);
    e->rng = 88172645463325252ULL ^ (uint64_t)getpid();
    const char* sp = getenv("QE_FAKE_SCRIPTS");
    FILE* f = sp ? fopen(sp, "r") : NULL;
    if (!f) { fprintf(stderr, "fake engine: QE_FAKE_SCRIPTS missing\n"); return NULL; }
    char* line = NULL;
    size_t cap = 0;
    while (getline(&line, &cap, f) > 0) {
        int* ids = malloc(sizeof(int) * (strlen(line) / 2 + 2));
        int n = 0;
        for (char* p = strtok(line, ", \n"); p; p = strtok(NULL, ", \n")) ids[n++] = atoi(p);
        if (!n) { free(ids); continue; }
        e->scripts = realloc(e->scripts, sizeof(int*) * (e->nscripts + 1));
        e->slen = realloc(e->slen, sizeof(int) * (e->nscripts + 1));
        e->scripts[e->nscripts] = ids;
        e->slen[e->nscripts++] = n;
    }
    fclose(f);
    const char* lg = getenv("QE_FAKE_LOG");
    if (lg && *lg) e->log = fopen(lg, "a");
    fprintf(stderr, "[fake-engine] %d slots, pool %lld tokens, %d scripts, prefill %.0f tok/s, step %.1f ms\n", e->nslots, e->pool, e->nscripts,
            e->prefill_tps, e->step_ms);
    return e;
}
void qe_destroy(void* p) { (void)p; }
int qe_max_context(void* p) { return ((E*)p)->max_t; }
void qe_set_sampling(void* p, float t, float tp, int k, float mp, unsigned long long seed) { (void)p, (void)t, (void)tp, (void)k, (void)mp, (void)seed; }
int qe_vocab(void* p) { return ((E*)p)->vocab; }
int qe_num_slots(void* p) { return ((E*)p)->nslots; }
long long qe_pool_tokens(void* p) { return ((E*)p)->pool; }
int qe_kv_in_ram(void* p) { (void)p; return 0; }
double qe_warmup(void* p, int m) { (void)p, (void)m; return 0; }
void qe_set_lookahead(void* p, int on) { (void)p, (void)on; }
void qe_set_concurrent(void* p, int on) { (void)p, (void)on; }
void qe_resume(void* p, int slot) { ((E*)p)->cur = slot; }
void qe_set_prio(void* p, int slot, int prio) { E* e = p; if (slot >= 0 && slot < e->nslots) e->s[slot].prio = prio; }
void qe_set_return(void* p, int slot, double sec) { E* e = p; if (slot >= 0 && slot < e->nslots) e->s[slot].ret = sec; }
void qe_set_session(void* p, unsigned long long key, int own_min) { (void)p, (void)key, (void)own_min; }
int qe_num_pinned(void* p) { (void)p; return 0; }
int qe_last_copied(void* p) { return ((E*)p)->last_copied; }
int qe_last_from_archive(void* p) { return ((E*)p)->last_from_arch; }
int qe_par_info(void* p, char* buf, int n) {
    (void)p;
    const char* j = "{\"mode\":\"pp\",\"fake\":true}";
    int l = (int)strlen(j);
    if (l + 1 > n) return -1;
    memcpy(buf, j, l + 1);
    return l;
}
int qe_pause_for(void* p, int n, int prio) { (void)p, (void)n, (void)prio; return 0; }
void qe_reset(void* p) {
    E* e = p;
    pthread_mutex_lock(&e->mu);
    for (int i = 0; i < e->nslots; i++) { e->s[i].hist.n = 0; e->s[i].active = 0; e->s[i].pf = 0; }
    e->narch = 0;
    e->nprefill = 0;
    pthread_mutex_unlock(&e->mu);
}
void qe_lookup_corpus(void* p, const int* ids, int n) { E* e = p; (void)ids; e->corpus_calls++; e->corpus_tokens += n; }

static long long active_tokens(E* e) {
    long long t = 0;
    for (int i = 0; i < e->nslots; i++) if (e->s[i].active) t += e->s[i].hist.n + 512;
    return t;
}
int qe_can_admit(void* p, int n) {
    E* e = p;
    pthread_mutex_lock(&e->mu);
    int free = 0;
    for (int i = 0; i < e->nslots; i++) if (!e->s[i].active) free = 1;
    int ok = n <= e->max_t && free && active_tokens(e) + n + 512 <= e->pool;
    pthread_mutex_unlock(&e->mu);
    return ok;
}
void qe_set_limit(void* p, int slot, int tokens) { E* e = p; if (slot >= 0 && slot < e->nslots) e->s[slot].limit = tokens; }

static int best_prefix(E* e, const int* ids, int n, int* from_slot, int* from_arch) {
    int best = 0;
    *from_slot = -1;
    *from_arch = -1;
    for (int i = 0; i < e->nslots; i++) {
        if (e->s[i].active) continue;
        int c = common(&e->s[i].hist, ids, n);
        if (c > best) { best = c; *from_slot = i; *from_arch = -1; }
    }
    for (int a = 0; a < e->narch; a++) {
        int c = common(&e->arch[a], ids, n);
        if (c > best) { best = c; *from_slot = -1; *from_arch = a; }
    }
    return best;
}
int qe_probe_cached(void* p, const int* ids, int n) {
    E* e = p;
    int fs, fa;
    pthread_mutex_lock(&e->mu);
    int c = best_prefix(e, ids, n, &fs, &fa);
    pthread_mutex_unlock(&e->mu);
    return c < n ? c : n - 1;
}
static void to_archive(E* e, Vec* h) {
    if (h->n < 64) return;
    if (e->narch == MAXARCH) { free(e->arch[0].t); memmove(&e->arch[0], &e->arch[1], sizeof(Vec) * (MAXARCH - 1)); memset(&e->arch[MAXARCH - 1], 0, sizeof(Vec)); e->narch--; }
    Vec* d = &e->arch[e->narch++];
    memset(d, 0, sizeof(Vec));
    vset(d, h->t, h->n);
}

int qe_start_begin(void* p, const int* ids, int n, int k, unsigned long long aff, int hint, void* emb, int rows, int* rope, int delta) {
    E* e = p;
    (void)k, (void)aff, (void)hint, (void)emb, (void)rows, (void)rope, (void)delta;
    pthread_mutex_lock(&e->mu);
    e->starts++;
    int rc = 0;
    if (n > e->max_t) rc = -3;
    for (int i = 0; i < n && !rc; i += 97) if (ids[i] < 0 || ids[i] >= e->vocab) rc = -2;
    if (!rc && e->busy_pct > 0 && (int)(rnd(e) % 100) < e->busy_pct) rc = (rnd(e) & 1) ? -4 : -6;
    if (!rc && e->nprefill >= 2) rc = -4;
    int fs = -1, fa = -1, c = 0, y = -1;
    if (!rc) {
        c = best_prefix(e, ids, n, &fs, &fa);
        if (c >= n) c = n - 1;
        if (fs >= 0 && c > 0) y = fs;
        else {
            long long oldest = -1;
            for (int i = 0; i < e->nslots; i++) {
                if (e->s[i].active) continue;
                if (!e->s[i].hist.n) { y = i; oldest = -2; break; }
                if (oldest < 0 || e->s[i].used < oldest) { oldest = e->s[i].used; y = i; }
            }
            if (y < 0) rc = -1;
            else if (oldest != -2) to_archive(e, &e->s[y].hist);
        }
    }
    if (!rc && active_tokens(e) + n + 512 > e->pool) rc = -1;
    if (rc) {
        e->refused++;
        if (e->log) { fprintf(e->log, "refused %d n=%d\n", rc, n); fflush(e->log); }
        pthread_mutex_unlock(&e->mu);
        return rc;
    }
    Slot* s = &e->s[y];
    if (fa >= 0 && fs < 0) { e->last_from_arch = 1; e->last_copied = c; }
    else { e->last_from_arch = 0; e->last_copied = 0; }
    vset(&s->hist, ids, n);
    s->active = 1;
    s->pf = 1;
    s->pf_pos = c;
    s->pf_total = n;
    s->reused = c;
    s->limit = 0;
    s->gen = 0;
    s->ended = 0;
    s->used = ++e->tick;
    s->ret = 0;
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++) h = mix(h, (uint64_t)ids[i]);
    s->h0 = h;
    s->script = e->nscripts ? (int)(h % (uint64_t)e->nscripts) : 0;
    e->nprefill++;
    e->last_slot = y;
    e->last_reused = c;
    e->cur = y;
    if (e->log) { fprintf(e->log, "start slot=%d n=%d reused=%d script=%d arch=%d h=%016llx\n", y, n, c, s->script, e->last_from_arch, (unsigned long long)s->h0); fflush(e->log); }
    pthread_mutex_unlock(&e->mu);
    return y;
}
int qe_prefill_more_slot(void* p, int slot, int budget) {
    E* e = p;
    pthread_mutex_lock(&e->mu);
    Slot* s = &e->s[slot];
    int rem = s->pf ? s->pf_total - s->pf_pos : 0;
    int take = rem < budget ? rem : budget;
    pthread_mutex_unlock(&e->mu);
    nap(1000.0 * take / e->prefill_tps);
    pthread_mutex_lock(&e->mu);
    if (s->pf) s->pf_pos += take;
    int done = !s->pf || s->pf_pos >= s->pf_total;
    pthread_mutex_unlock(&e->mu);
    return done;
}
int qe_prefill_more(void* p, int budget) { return qe_prefill_more_slot(p, ((E*)p)->cur, budget); }
static int script_tok(E* e, Slot* s, int k) {
    if (!e->nscripts) return e->eos;
    int* sc = e->scripts[s->script];
    return k < e->slen[s->script] ? sc[k] : e->eos;
}
int qe_start_finish_slot(void* p, int slot) {
    E* e = p;
    pthread_mutex_lock(&e->mu);
    Slot* s = &e->s[slot];
    s->pf = 0;
    if (e->nprefill > 0) e->nprefill--;
    int t = script_tok(e, s, 0);
    s->gen = 1;
    vpush(&s->hist, t);
    if (t == e->eos) s->ended = 1;
    e->last_slot = slot;
    e->last_reused = s->reused;
    pthread_mutex_unlock(&e->mu);
    return t;
}
int qe_start_finish(void* p) { return qe_start_finish_slot(p, ((E*)p)->cur); }
int qe_num_prefills(void* p) { return ((E*)p)->nprefill; }
int qe_prefill_pos(void* p, int slot) { E* e = p; return e->s[slot].pf ? e->s[slot].pf_pos : -1; }
int qe_start3(void* p, const int* ids, int n, int k, unsigned long long aff, int hint) {
    int y = qe_start_begin(p, ids, n, k, aff, hint, NULL, 0, NULL, 0);
    if (y < 0) return y;
    qe_prefill_more_slot(p, y, n);
    return qe_start_finish_slot(p, y);
}
static int step_slot(E* e, Slot* s, int* out) {
    int want = 1 + (int)(rnd(e) % 4), n = 0;
    while (n < want && !s->ended) {
        if (s->limit > 0 && s->gen >= s->limit + 1) { s->ended = 1; break; }
        int t = script_tok(e, s, s->gen);
        out[n++] = t;
        vpush(&s->hist, t);
        s->gen++;
        if (t == e->eos) s->ended = 1;
    }
    return n;
}
void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt) {
    E* e = p;
    nap(e->step_ms + e->slot_ms * n);
    pthread_mutex_lock(&e->mu);
    for (int i = 0; i < n; i++) cnt[i] = step_slot(e, &e->s[slots[i]], out + i * 64);
    pthread_mutex_unlock(&e->mu);
}
int qe_spec_step(void* p, int* out) {
    E* e = p;
    nap(e->step_ms + e->slot_ms);
    pthread_mutex_lock(&e->mu);
    int n = step_slot(e, &e->s[e->cur], out);
    pthread_mutex_unlock(&e->mu);
    return n;
}
int qe_last_reused(void* p) { return ((E*)p)->last_reused; }
int qe_last_slot(void* p) { return ((E*)p)->last_slot; }
void qe_release(void* p, int slot) {
    E* e = p;
    pthread_mutex_lock(&e->mu);
    Slot* s = &e->s[slot];
    if (s->pf && e->nprefill > 0) e->nprefill--;
    s->active = 0;
    s->pf = 0;
    if (e->log) { fprintf(e->log, "release slot=%d gen=%d\n", slot, s->gen); fflush(e->log); }
    pthread_mutex_unlock(&e->mu);
}
void qe_prefill_cancel(void* p, int slot) { E* e = p; pthread_mutex_lock(&e->mu); e->s[slot].pf_total = e->s[slot].pf_pos; pthread_mutex_unlock(&e->mu); }
int qe_archive_more(void* p, long long budget) { (void)p, (void)budget; return 1; }
void qe_persist(void* p) { (void)p; }
int qe_num_archives(void* p) { return ((E*)p)->narch; }
int qe_num_disk_archives(void* p) { (void)p; return 0; }
int qe_disk_flush(void* p, double s) { (void)p, (void)s; return 1; }
void qe_slot_info(void* p, int slot, long long* b) {
    E* e = p;
    Slot* s = &e->s[slot];
    b[0] = 0; b[1] = e->max_t; b[2] = s->hist.n; b[3] = s->active; b[4] = s->used; b[5] = s->prio; b[6] = 0;
}
void qe_archive_info(void* p, double* a) { E* e = p; memset(a, 0, sizeof(double) * 6); a[0] = e->narch; }
void qe_pool_counters(void* p, long long* c) { (void)p; memset(c, 0, sizeof(long long) * 6); }
int qe_slot_counters(void* p, long long* d, int n) {
    E* e = p;
    memset(d, 0, sizeof(long long) * n);
    int act = 0;
    for (int i = 0; i < e->nslots; i++) act += e->s[i].active;
    d[0] = e->nslots; d[1] = act;
    return n < 9 ? n : 9;
}
int qe_conv_list(void* p, long long* out, int max) {
    E* e = p;
    int k = 0;
    for (int i = 0; i < e->nslots && k < max; i++) {
        if (!e->s[i].hist.n) continue;
        long long* r = out + 6 * k++;
        r[0] = 1000 + i; r[1] = e->s[i].hist.n; r[2] = i; r[3] = 1000; r[4] = e->s[i].used; r[5] = e->s[i].active;
    }
    return k;
}
