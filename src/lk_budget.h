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

// [w64-ema] the long-lookup window of a slot's next step from the EMA of the accepted length (accept_len = the drafts
// the step accepted + 1, the bonus token), the third and simplest policy after AIMD on the acceptance and a bandit on
// tokens/ms both measured worse than a fixed 16 (docs/REVIEW-AIMD.md). The accepted length IS tokens per step: a step
// costs 10.71 + 0.424 * rows ms on 2x3090 (docs/SM86-PROFILE.md 2.3, R2 = 0.93), so tokens/step / step_ms =
// acc / (10.71 + 0.424 * (width + 1)), and rows past the accepted length are verified and rejected (measured -0.285
// accepted tokens/row past 17 rows, docs/SM86-PROFILE.md 3.2) while rows below it leave accepted tokens on the table:
// aiming the window at the EMA therefore puts the step on the measured knee in whichever regime the slot is in (17 rows
// cold, 33 warm, one engine and one build: docs/SM86-PROFILE.md 3.3), where a fixed 16 is right in only one of them.
// This is SGLang's adaptive rule (clamp(round(EMA(accept_len)) + 1), alpha 0.2, warmup 10, update every 5 batches,
// docs/REF-SPEC-POLICY.md 2.6) moved to the host, where our plan already is; vLLM cannot do it under pipeline
// parallelism at all (its cost curves exist only on the last rank). The warmup and the cadence are exactly what our
// AIMD arm lacked: a width that moves every step never converges inside a 38-42 step reply (docs/SM86-PROFILE.md 3.4).
// Contract: ema is the slot's own state (ema < 0 = not initialised, and then the first sample becomes the EMA whatever
// the cadence says); *steps is the caller's counter and the caller owns the cadence (NULL = no counter, so every call
// updates); a call within warmup updates on every call, then one call in update_every does, and any other call leaves
// the EMA alone and returns the previous width. The result is kb (the plain plan: no long step) or a long width in
// [kb + 1, wmax] for the caller's rows = width + 1; alpha, accept_len and the bounds are clamped and the stored EMA is
// held in [0, wmax], so no nonsense env and no single off-the-charts match can produce a zero, negative or out-of-range
// width (and one long match cannot lock the window open past wmax).
inline int ema_width(float& ema, int accept_len, int kb, int wmin, int wmax,
                     float alpha = 0.2f, int warmup = 10, int update_every = 5, int* steps = nullptr) {
    const int k = std::max(1, kb);                          // the drafts of the plain plan (its rows are k + 1)
    const int lo = std::max(1, wmin);                       // a long step is at least one draft
    const int hi = std::max(lo, wmax);                      // and never wider than wmax, nor than that floor
    const int wm = std::max(0, warmup);                     // a negative warmup is no warmup at all
    const int ue = std::max(1, update_every);               // a cadence of 0 or less updates every call
    const float a = std::min(1.0f, std::max(0.0f, alpha));  // a nonsense alpha neither freezes nor overshoots the EMA
    const float x = (float)std::max(0, accept_len);         // a nonsense accept_len cannot make a negative sample
    const float capf = (float)hi;                           // the stored EMA never rises above wmax
    int n = 1;                                              // no counter: every call is an update turn
    if (steps) {
        if (*steps < INT_MAX) (*steps)++;                   // the caller's counter, one per call, never overflowed
        n = *steps;
    }
    const bool warm = steps == nullptr || n <= wm;           // warmup: every call updates, so the EMA converges early
    const bool due = !warm && (n - wm) % ue == 0;            // afterwards one call in update_every updates
    if (ema < 0.0f) ema = x;                                // not initialised: the first sample is the EMA itself
    else if (warm || due) ema += a * (x - ema);             // ema = ema + alpha * (sample - ema)
    ema = std::min(std::max(0.0f, ema), capf);              // held in [0, wmax]: a nonsense sample cannot poison the slot
    const int r = ema >= capf ? hi : (int)(ema + 0.5f);     // round half up (at the cap it is wmax itself, not its float)
    const int w = std::min(std::max(r, lo), hi);            // clamp(round(ema), wmin, wmax)
    return w > k ? w : k;                                   // a width <= kb means 'no long step': the plain kb drafts
}

// [w64-batch] the row ceiling of one launch: the rows it may spend before an extra row stops paying. The plain plans
// of its slots (nrun * (kb + 1) rows) are mandatory; past them the profile prices a row at 0.424 ms and the break-even
// is ~0.4 accepted tokens/row at 16 drafts (17 rows, b * acc / t_step, docs/SM86-PROFILE.md 3.2), so the paid marginal work of
// one launch is the 14 rows of the measured optimum (17 rows at nrun = 1, kb = 2: 1 anchor + 2 plain drafts + 14
// lookup rows). Hence min(maxm, nrun * (kb + 1) + 14): the slack is paid per launch (the 0.424 ms/row price is one
// step's), not per slot, while MAXM stays hard. (The warm/copying regime that measured 33 rows is not modelled here:
// a caller that knows its fixture can pass another row_ceiling to batch_width instead.)
inline int row_ceiling(int maxm, int nrun, int kb) {
    const int n = std::max(1, nrun);
    const int k = std::max(1, kb);
    const int plain = n > INT_MAX / (k + 1) ? INT_MAX : n * (k + 1);   // launch geometry is small; a nonsense caller cannot overflow
    const int paid = plain > INT_MAX - 14 ? INT_MAX : plain + 14;      // the mandatory rows plus the paid marginal rows
    return maxm > 0 ? std::min(maxm, paid) : paid;                     // and never more than the launch may spend
}

// [w64-batch] the long-lookup drafts of one slot in a launch that shares MAXM rows between nrun slots. The width is
// min(match, wmax, lkb::cap) - the fair share is what keeps every other slot at k + 1 - and is then paid for: a batch
// whose last step spent more rows than row_ceiling sheds this slot's share of the overage (0.424 ms/row, and past 17
// rows the measured slope is -0.285 accepted tokens/row, so those rows lose), and after 3 fallbacks in a row the width
// halves (again every 3) down to wmin, because a batch that cannot fit wide rows should stop planning them (measured
// lookup_share 0.375 at W32 against 1.000 at W16: at W32 five steps in eight ran no long step at all). A match longer
// than the plain plan is never widened by less than one draft past it (one row past the plain kb + 1 rows): a long step
// that does not beat the plain one only buys the lookup's extra shape. The default row_ceiling = 17 is the single-slot
// measured one: a batched call site passes lkb::row_ceiling(maxm, nrun, kb) instead (batch_seg_rows does it for you).
inline int batch_width(int match, int kb, int nrun, int maxm, int rows_used, int fell_back, int wmin, int wmax, int row_ceiling = 17) {
    const int k = std::max(1, kb);                                          // the drafts of the plain plan (rows = k + 1)
    const int n = std::max(1, nrun);                                        // the slots of the launch
    if (match <= k || wmax <= k) return k;                                  // (a) no match, or a width cap that fits no long step
    const int capw = cap(maxm, n, k);                                       // (b) this slot's fair share of MAXM
    if (capw <= k) return k;                                                // the budget fits no row past the plain plan
    const int hi = std::min(match, std::min(wmax, capw));                   // (c) never more than the match, wmax or the budget
    const int floorw = std::min(hi, std::max(k + 1, std::max(1, wmin)));    // (e) one draft past plain, at least wmin, never above hi
    int w = hi;
    if (row_ceiling > 0 && rows_used > row_ceiling) {                        // (c) the batch already spends rows that do not pay:
        const int over = rows_used - row_ceiling;                           // shed this slot's fair share of them (round up),
        w -= (over - 1) / n + 1;                                            // so an over-wide launch comes back toward the ceiling
    }
    w = std::max(w, floorw);                                                // (e) a long step stays one row past the plain plan
    if (fell_back >= 3) w = std::max(floorw, w >> std::min(fell_back / 3, 8));  // (d) 3 fallbacks in a row halve it (to 1/256), down to wmin
    return std::min(w, hi);                                                 // never above the fair share, wmax or the match
}

// [w64-batch] the rows and the accept limit of one segment, from the same inputs as batch_width: the cost ceiling comes
// from lkb::row_ceiling(maxm, nrun, kb) (row_cap overrides it, 0 disables it), lkb::draft_rows applies the usual clamps
// and the quantum q (a long step needs a whole q of drafts, so q > 1 can round a minimal long width back to the plain
// plan), rows = 1 + drafts, lim = rows - 1 (the last verified row stays pending).
struct BatchPlan { int rows, lim; };

inline BatchPlan batch_seg_rows(int match, int kb, int nrun, int maxm, int rows_used, int fell_back, int wmin, int wmax,
                                int row_cap = -1, int q = 1) {
    const int k = std::max(1, kb);
    const int rc = row_cap >= 0 ? row_cap : row_ceiling(maxm, nrun, k);     // row_cap = 0 disables the cost ceiling
    const int w = batch_width(match, k, nrun, maxm, rows_used, fell_back, wmin, wmax, rc);
    const int L = draft_rows(w, k, INT_MAX, INT_MAX, 0, std::max(1, q));    // (rows = 1 + drafts, never below k)
    const int rows = 1 + L;
    return {rows, rows - 1};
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

// [w64-batch] the rows of every segment of ONE launch, allocated by value instead of by an equal share of MAXM.
// Why (FLASH_PPB_EVROWS=1): the persistent pipeline sizes each segment with lkb::cap(MAXM, ncall, kb) - the fair
// share over the slots of the CALL - while a launch carries only one group of the call (FLASH_PPB_GROUPS). With 4
// slots in 2 groups each launch has 2 segments: the budget leaves (MAXM - 3) / 2 = 30 drafts per segment while cap
// hands out 13, so the launch plans 2 x 14 = 28 of its 64 rows (44 %) although it could carry 62
// (docs/WIDE-BATCH-POLICY.md 1.4, READ in the code). The measured
// price of the mismatch is already in the tree: a 4-slot arm runs 660.6 tok/s at lmax 8 against 614.4 at lmax 16
// (src/flash/flash_seq.cu:341-348, 1 card). The plain kb + 1 rows of every segment are mandatory; the slack is split
// in proportion to each segment's value - the drafts it is expected to use - never past its own match and never past
// ceiling rows (row_ceiling of the launch), and the remainder is water-filled one row at a time to the segment with
// the highest value per row it already holds, so a segment with a short match lends its share to a long one instead
// of idling it. sum(out) <= maxm by construction, so the CHECK(m <= MAXM) in batch_launch cannot trip on the result
// (the MAXM shrink in the caller stays the backstop). Pure: no env, no state, no log; unit-tested next to lkb::cap.
// match[i]: the drafts the lookup found for the segment (0: none). val[i]: its value weight (<= 0: match[i]).
// ceiling: the per-segment row cap (<= 0: none; below kb + 1 it is raised to kb + 1, the plain rows win).
// out[i]: rows in [kb + 1, min(1 + match[i], ceiling)].
// Returns sum(out). Ties go to the larger value, then the larger remaining room, then the lower index.
inline int alloc_rows(const int* match, const int* val, int kb, int n, int maxm, int* out, int ceiling) {
    if (n <= 0 || !out) return 0;
    const int base = std::max(0, kb) + 1;  // the plain plan: kb drafts and one anchor row
    int sum = 0;
    for (int i = 0; i < n; i++) out[i] = base, sum += base;
    if (maxm <= n * base) return sum;      // no slack (the caller's geometry check keeps n * (kb + 1) <= maxm anyway)
    const int slack = maxm - n * base;
    std::vector<int> room((size_t)n, 0);   // rows this segment may still take above base
    std::vector<long long> w((size_t)n, 0);
    long long wsum = 0;
    for (int i = 0; i < n; i++) {
        const int m = match ? std::max(0, std::min(match[i], maxm)) : 0;  // a row is 1 + one draft
        int hi = 1 + m;
        if (ceiling > 0) hi = std::min(hi, ceiling);
        room[i] = std::max(0, hi - base);
        w[i] = val ? std::max(0, val[i]) : 0;
        if (w[i] == 0) w[i] = m;           // no value given: the match itself is the only weight there is
        wsum += w[i];
    }
    if (wsum <= 0) return sum;             // nothing to spend on anywhere: the plain plan
    int left = slack;
    for (int i = 0; i < n; i++) {          // (b) in proportion to value, capped by the segment's own room
        const int add = (int)std::min<long long>((long long)slack * w[i] / wsum, room[i]);
        out[i] += add;
        left -= add;
    }
    while (left > 0) {                     // (c) water-fill the remainder: value per row held, highest first
        int best = -1;
        for (int i = 0; i < n; i++) {
            if (out[i] - base >= room[i]) continue;
            if (best < 0) { best = i; continue; }
            const int ri = out[i] - base, rb = out[best] - base;
            const long long li = w[i] * out[best], lb = w[best] * out[i];  // w[i] / out[i] ? w[best] / out[best]
            bool take;
            if (li != lb) take = li > lb;
            else if (w[i] != w[best]) take = w[i] > w[best];
            else take = (room[i] - ri) > (room[best] - rb);
            if (take) best = i;
        }
        if (best < 0) break;               // every segment is at its match or its ceiling
        out[best]++;
        left--;
    }
    sum = 0;
    for (int i = 0; i < n; i++) sum += out[i];
    return sum;
}

// [evrows2] the per-row survival of a segment's rows under the launch's lossy stage: S_i(d) = P(the step's chain
// reaches draft d), i.e. the probability that a row allocated at depth d pays one accepted token. The input is the
// segment's own step history: steps[j] = tokens the j-th step returned (accepted drafts + one anchor row), lims[j] =
// the accept limit it was offered (rows - 1). Kaplan-Meier by cohort: of the steps that offered row d, the share that
// reached it. A segment's counts are blended with the launch's other segments (leave-one-out) so a fresh segment
// inherits a prior instead of nothing; Beta(1,1) smoothing keeps a 1-2 step history from reading exactly 0 or 1.
// Depths past the deepest offered row continue the last estimate at a 1/2 hazard per row (conservative: the match
// cap, 1 + blk_got, is the only other bound the allocator has). Q16 fixed point, no FP: deterministic across
// compilers. sv is [n][ev_max], draft d at sv[i * ev_max + d] for d = 1..ev_max-1; -1 = no evidence anywhere, and
// alloc_rows_ev then keeps today's plan for that segment.
constexpr int ev_max = 64;  // the engine's MAXP: one anchor row + at most 63 drafts

inline void ev_surv_tables(const int* steps, const int* lims, int n, int stride, const int* hist, int kmax, int* sv) {
    if (n <= 0 || !sv || stride <= 0 || kmax <= 0) return;
    if (kmax > ev_max - 1) kmax = ev_max - 1;
    const int W = kmax + 1;
    std::vector<int> num((size_t)n * W, 0), den((size_t)n * W, 0);
    for (int i = 0; i < n; i++) {
        const int h = std::max(0, std::min(hist ? hist[i] : 0, stride));
        for (int j = 0; j < h; j++) {
            const int L = std::max(0, lims[(size_t)i * stride + j]);
            const int A = std::max(0, std::min(L, steps[(size_t)i * stride + j] - 1));
            const int top = std::min(L, kmax);
            for (int d = 1; d <= top; d++) {
                den[(size_t)i * W + d]++;
                if (A >= d) num[(size_t)i * W + d]++;
            }
        }
    }
    std::vector<int> prev((size_t)n, -1);  // survival is non-increasing: a cohort ratio of a small sample is not
    for (int d = 1; d <= kmax; d++) {
        long long pn = 0, pd = 0;
        for (int i = 0; i < n; i++) pn += num[(size_t)i * W + d], pd += den[(size_t)i * W + d];
        for (int i = 0; i < n; i++) {
            const long long ni = num[(size_t)i * W + d], di = den[(size_t)i * W + d];
            const long long on = pn - ni, od = pd - di;  // the other segments: a prior, never this segment twice
            long long s = -1;
            if (di > 0 && od > 0) {
                const long long so = ((on + 1) << 16) / (od + 2);  // the pooled prior, smoothed
                s = ((ni << 16) + 2 * so) / (di + 2);              // this segment, two pseudo-observations of it
            } else if (di > 0) {
                s = ((ni + 1) << 16) / (di + 2);
            } else if (od > 0) {
                s = ((on + 1) << 16) / (od + 2);
            }
            if (s >= 0 && prev[i] >= 0 && s > prev[i]) s = prev[i];
            sv[(size_t)i * ev_max + d] = (int)s;
            prev[i] = (int)s;
        }
    }
    for (int i = 0; i < n; i++) {  // no evidence at a depth anywhere: halve the deepest estimate per row
        int prev = -1;
        for (int d = 1; d <= kmax; d++) {
            int& s = sv[(size_t)i * ev_max + d];
            if (s < 0) s = prev >= 0 ? prev >> 1 : -1;
            prev = s;
        }
    }
}

// [evrows2] the rows of every segment with the stage's loss priced in. Same contract as alloc_rows (kb + 1 rows
// are mandatory; sum(out) <= maxm; never past the match, the ceiling or maxm; ties: larger value of the next row,
// then the larger val weight, then the larger remaining room, then the lower index), but the value of a row is no
// longer linear in the rows held: the next row of segment i is worth S_i(d) - lambda * c_row accepted tokens, where
// S_i is that segment's own survival at draft depth d (ev_surv_tables) and c_row is one row's full stage pass in
// accepted-token units (0.56 ms/row for the added lookup row; the 0.424 average also prices the two MTP rows).
// highest next-row value: the water-fill of a concave value, which stops at the interior maximum where the next row
// no longer pays for the stage time it occupies (sum(out) may then stay below maxm: the unused rows are the win).
// lambda <= 0 (FLASH_PPB_EVDROP=0, the default) or no survival table: alloc_rows exactly - today's plan.
// Pure: no env, no state, no log; unit-tested next to alloc_rows.
inline int alloc_rows_ev(const int* sv, const int* match, const int* val, int kb, int n, int maxm, int* out, int ceiling,
                         double lambda, double c_row) {
    if (n <= 0 || !out) return 0;
    bool any = false;
    for (int i = 0; sv && i < n && !any; i++)
        for (int d = 1; d < ev_max && !any; d++) any = sv[(size_t)i * ev_max + d] >= 0;
    if (!any || !(lambda > 0.0) || !(c_row > 0.0)) return alloc_rows(match, val, kb, n, maxm, out, ceiling);
    const int base = std::max(0, kb) + 1;
    int sum = 0;
    for (int i = 0; i < n; i++) out[i] = base, sum += base;
    if (maxm <= sum) return sum;
    std::vector<int> room((size_t)n, 0);
    std::vector<long long> w((size_t)n, 0);
    for (int i = 0; i < n; i++) {
        const int m = match ? std::max(0, std::min(match[i], maxm)) : 0;
        int hi = 1 + m;
        if (ceiling > 0) hi = std::min(hi, ceiling);
        room[i] = std::max(0, hi - base);
        w[i] = val ? std::max(0, val[i]) : 0;
        if (w[i] == 0) w[i] = m;
    }
    long long cost = (long long)(lambda * c_row * 65536.0 + 0.5);  // one row's pass, Q16 accepted tokens
    if (cost < 0) cost = 0;
    int left = maxm - sum;
    while (left > 0) {
        int best = -1;
        long long bestv = 0;
        for (int i = 0; i < n; i++) {
            if (out[i] - base >= room[i]) continue;
            const int d = out[i];  // rows held = 1 anchor + d drafts: the next row offers draft d
            if (d <= 0 || d >= ev_max) continue;
            const int s = sv[(size_t)i * ev_max + d];
            if (s < 0) continue;
            const long long v = (long long)s - cost;
            bool take;
            if (best < 0) take = true;
            else if (v != bestv) take = v > bestv;
            else if (w[i] != w[best]) take = w[i] > w[best];
            else take = (room[i] - (out[i] - base)) > (room[best] - (out[best] - base));
            if (take) best = i, bestv = v;
        }
        if (best < 0 || bestv <= 0) break;  // the interior maximum: no next row pays for its stage pass
        out[best]++;
        left--;
    }
    sum = 0;
    for (int i = 0; i < n; i++) sum += out[i];
    return sum;
}

}
