// CPU-only unit test of src/flash/flash_guards.h ([drf-warm]): the warmup windows and the width check, no CUDA, no
// engine, no GPU. The /tmp self-test in docs/GUARDS.md §6 was never committed: this is it as a ctest target.
//
//   g++ -std=c++20 -I src tests/flash_guards_unit.cpp -o /tmp/fgu && /tmp/fgu
//
// ctest: add flash_guards_unit to the foreach() list in CMakeLists.txt (the Docker test stage builds every name
// `ctest -N` prints, so no Dockerfile change).
//
// Every scenario that must abort runs in a fork(): qe_fatal_check() exits 75 (the engine's restartable code), and a
// window is a static in an inline function, so a scenario's FLASH_DRF_WARM must be set before its first note.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// src/common.h declares [[noreturn]] void qe_fatal_check(); the header only calls it. A test cannot exit the whole
// process, so this stub exits 75 and the parent compares the exit code.
[[noreturn]] void qe_fatal_check() {
    std::fflush(stderr);
    std::_Exit(75);
}

#include "flash/flash_guards.h"

static int fails = 0;
#define EXPECT(c)                                                            \
    do {                                                                     \
        if (!(c)) { if (fails++ < 25) printf("FAIL %d: %s\n", __LINE__, #c); }  \
    } while (0)

// a dflash2 step of slot `slot` (the single-sequence path: c = 1)
static FgStep st(int slot, int drafter = 1) { return FgStep{nullptr, slot, drafter, 0, 1, 0, 1, 1}; }

// run `fn` in a child; the child's exit code is the scenario's result (0: survived, 75: the guard fired)
static int in_child(void (*fn)()) {
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t p = fork();
    if (p == 0) {
        fn();
        std::_Exit(0);
    }
    int status = 0;
    if (waitpid(p, &status, 0) != p) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// --- the warmup window (fg_warm_note) -------------------------------------------------------------
static void w_healthy() {  // 1 draft offered, 1 accepted, every step: never a failure
    for (int i = 0; i < 200; i++) fg_warm_note(st(0), 1, 2);
}
static void w_zero_draft() {  // the adaptive length picks 0 drafts: offered == 0 is NOT an error
    for (int i = 0; i < 200; i++) fg_warm_note(st(0), 0, 1);
}
static void w_accept_zero() {  // drafts offered, none accepted, for a whole window: the silent failure
    for (int i = 0; i < 32; i++) fg_warm_note(st(0), 6, 1);
}
static void w_accept_zero_slot4() {  // the same on another slot of the same worker
    for (int i = 0; i < 32; i++) fg_warm_note(st(4), 6, 1);
}
static void w_two_slots_interleaved() {  // 16 bad steps of each slot: neither window is full
    for (int i = 0; i < 16; i++) { fg_warm_note(st(0), 6, 1); fg_warm_note(st(1), 6, 1); }
}
static void w_reset() {  // a new prompt (position 0) restarts the window: 20 + 20 bad steps never fill one
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
    fg_warm_reset(nullptr, 0);
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
}
static void w_forget() {  // a dropped drafter (dfl_drop) forgets every slot of its worker
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
    fg_warm_forget(nullptr);
    for (int i = 0; i < 20; i++) fg_warm_note(st(0), 6, 1);
}
static void w_window_closes() {  // 31 good steps + 1 bad: the window closed with an acceptance, no failure
    for (int i = 0; i < 31; i++) fg_warm_note(st(0), 6, 6);
    fg_warm_note(st(0), 6, 1);
}
static void w_next_window_fails() {  // ... and the next window (all bad) does fail: a mid-session failure is caught
    for (int i = 0; i < 31; i++) fg_warm_note(st(0), 6, 6);
    fg_warm_note(st(0), 6, 1);
    for (int i = 0; i < 32; i++) fg_warm_note(st(0), 6, 1);
}
static void w_threshold3() {  // FLASH_DRF_WARM=3: two bad steps pass, the third closes the window
    setenv("FLASH_DRF_WARM", "3", 1);
    for (int i = 0; i < 3; i++) fg_warm_note(st(0), 6, 1);
}
static void w_threshold3_two() {
    setenv("FLASH_DRF_WARM", "3", 1);
    for (int i = 0; i < 2; i++) fg_warm_note(st(0), 6, 1);
}
static void w_off() {  // FLASH_DRF_WARM=0: off completely
    setenv("FLASH_DRF_WARM", "0", 1);
    for (int i = 0; i < 200; i++) fg_warm_note(st(0), 6, 1);
}
// --- the window is per (worker, slot, drafter) since 180f71c: an MTP accept must not mask a dead DFlash2 -----
static void w_mtp_good_df2_dead() {  // 16 accepting MTP steps + 16 dead DFlash2 steps: different windows
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 0), 6, 6);   // mtp: 5 accepted per step
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 1), 6, 1);   // dflash2: none accepted, 16 of 32 steps
}
static void w_mtp_good_df2_dead_full() {  // ... the DFlash2 window still fills on its own
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 0), 6, 6);
    for (int i = 0; i < 32; i++) fg_warm_note(st(0, 1), 6, 1);
}
static void w_unlabelled_is_mtp() {  // a step the caller did not label (drafter 2) counts as mtp: 16 + 16 fill one window
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 2), 6, 1);
    for (int i = 0; i < 16; i++) fg_warm_note(st(0, 0), 6, 1);
}

// --- the width guard (fg_width_check): drafts written == drafts the plan carries -------------------
static void d_equal() { fg_width_check(16, 16, "dfl_batch"); }
static void d_short() { fg_width_check(16, 7, "dfl_batch"); }

int main() {
    EXPECT(in_child(w_healthy) == 0);
    EXPECT(in_child(w_zero_draft) == 0);
    EXPECT(in_child(w_accept_zero) == 75);
    EXPECT(in_child(w_accept_zero_slot4) == 75);
    EXPECT(in_child(w_two_slots_interleaved) == 0);
    EXPECT(in_child(w_reset) == 0);
    EXPECT(in_child(w_forget) == 0);
    EXPECT(in_child(w_window_closes) == 0);
    EXPECT(in_child(w_next_window_fails) == 75);
    EXPECT(in_child(w_threshold3) == 75);
    EXPECT(in_child(w_threshold3_two) == 0);
    EXPECT(in_child(w_off) == 0);
    EXPECT(in_child(w_mtp_good_df2_dead) == 0);      // an MTP accept does not mask a dead DFlash2 window
    EXPECT(in_child(w_mtp_good_df2_dead_full) == 75);
    EXPECT(in_child(w_unlabelled_is_mtp) == 75);     // drafter 2 == mtp
    EXPECT(in_child(d_equal) == 0);
    EXPECT(in_child(d_short) == 75);

    // --- the drafter chain length vs the accept scan (the 180f71c contract) -------------------------
    // The engine's arithmetic, written down once. A step's plan carries `rows` verify rows per segment; the
    // accept scan (k_accept_b: kl = min(srow[s+1]-srow[s]-1, lim[s])) reads up to `rows - 1` drafts, capped by the
    // segment's accept limit; the block writes `kd = min(kv, C)` drafts (C = FLASH_DFLASH_B - 1: the call site passes
    // std::min(m - 1, 7)), and since 180f71c the guard is called with the CLAMPED plan: fg_width_check(min(kv, C), kd).
    // So it fires only on a genuinely short write, never on a legal wide plan - and it therefore cannot see the one
    // residual risk: a caller whose accept limit is wider than the block lets the scan read rows nobody wrote.
    for (int C = 1; C <= 8; C++) {
        for (int rows = 1; rows <= 65; rows++) {
            for (int lim = 0; lim <= 64; lim += 7) {
                const int kv = rows - 1;                             // drafts the plan carries
                const int planned = std::min(kv, C);                 // the plan as the block can carry it
                const int kd = std::min(kv, C);                      // drafts the block writes
                const int kl = std::min(rows - 1, lim);              // drafts the accept scan reads at most
                const bool guard = planned != kd;                    // fg_width_check's condition (180f71c)
                EXPECT(!guard);                                      // a legal plan is never an error
                if (lim <= C) EXPECT(kl <= kd);                      // the invariant, when the limit is clamped too
                else if (rows - 1 > C) EXPECT(kl > kd);              // residual risk: a wide plan with an unclamped limit
                else EXPECT(kl == kd);                               // the plan fits the block: nothing to read past it
            }
        }
    }
    {  // the write shapes the engine actually passes (C = 7): silent for every plan, fatal only on a short write
        struct Case { int m, kd, fires; };
        const Case cases[] = {{1, 0, 0}, {2, 1, 0}, {8, 7, 0}, {9, 7, 0}, {17, 7, 0}, {44, 7, 0}, {64, 7, 0}, {65, 7, 0}};
        for (const Case& c : cases) {
            const int kv = c.m - 1, kd = std::min(kv, 7), planned = std::min(kv, 7);
            EXPECT(kd == c.kd);
            EXPECT((planned != kd) == (c.fires != 0));
        }
    }
    if (fails) {
        printf("flash_guards_unit: %d failures\n", fails);
        return 1;
    }
    printf("flash_guards_unit: ok\n");
    return 0;
}
