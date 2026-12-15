# PR-BRANCHES — the six local branches cut from `df5f18d`

Made 2026-12-14 from `docs/PR-PLAN.md` (485 lines). Base: upstream `v2.3.0 = df5f18d`, **not** `HEAD`.
Nothing was pushed, no remote was touched, no PR was opened. `feat/w64-pp` in the main worktree was not
modified: every branch was built in the throw-away worktree `/tmp/qepr` (a second checkout of the same
repository), so the working tree of `/home/aleksei/Projects/homelab/ai/qengine` stayed where the other agents left it.

Method: a branch is `git branch pr/<n>-<slug> <base>` plus the **code diff of the commits the plan lists,
restricted to the files of that PR** (`git diff <sha>^ <sha> -- <files>` applied by `cherry-pick -n` /
`git apply`). Every `docs/**` and `bench/w64/**` add/modify-delete conflict was dropped, never merged.
The plan's own §3.5 recipe (`git checkout <sha> -- <file>`) was **not** used: a whole file from a W64 commit
also carries the fork-only code of base `68e7021` (+4 701 lines against `df5f18d`), which would contaminate
the PR. A diff restricted to the file keeps only the commit's own hunks.

Verification of every branch: no `docs/`, no `bench/w64/`, no `bench/**` (except PR-6), no
`flash_dfl.cuh`, `server/engine.py`, `server/qe_capi.h`, `Dockerfile`. CPU tests were built and run here
where they exist; the CUDA side was not rebuilt (docker/GPU are forbidden in this session), so the PR body
must still say "needs a green gate run".

## Table

| branch | PR title | base | commits picked (code only) | files | +/- (own) | tests | needs a decision |
|---|---|---|---|---|---|---|---|
| `pr/1-wide-verify` `08cd371` | flash: verify up to 64 rows | `df5f18d` | `9d9739d` `3b6a878` `5efbbc0` `1f85398` `b550db4` `329010e` `6b4c232`(flash.cu) `8a11c5b` `48cbd44`(flash.cu, capi) `3f8d124`(capi) `f9b65c6`(headers/tests/CMake); `seg_rows` ported from `68e7021` | 12 | +335/−100 | `yflush_unit`, `step_budget_unit` (ctest, CPU, both green here) | R1-1 `seg_rows` vs their `b.lim=k`; 47–49-row parity; `MAXP-1`→63; `IDX_TAIL` +2 MB |
| `pr/2-evrows-budget` `3fe1fdb` | flash: split the launch's row budget by value (FLASH_PPB_EVROWS) | `pr/1` | `9d9739d`(cap) `6b4c232`(alloc_rows, bg_task) `736d325`(row_ceiling) `5f513cf`(default 1) `d3d280e`(evlk gate, default 0) | 3 | +134/−4 | `lk_budget_unit` (cap/row_ceiling/alloc_rows props, green here) | cap changes every multi-slot plan even at EVROWS=0; no isolated arm |
| `pr/3-batch-invariant` `2f8f668` | flash: batch-invariant decode mode (FLASH_BATCH_INVARIANT) | `pr/1` | `27c3cdc`(flash.cu) | 1 | +36/−2 | none (CPU test cannot reach flash.cu) | −5.6 %; necessary not sufficient; now needs `FLASH_HC_DEC_MAX=64` explicitly |
| `pr/4-drafter-guards` `db391fb` | flash: drafter warmup and plan-width guards (FLASH_DRF_WARM) | `pr/1` | `5f513cf` `48cbd44` `180f71c` `f9b65c6`(test) `401ff0f`(post-plan warn fix) | 5 | +189/−1 | `flash_guards_unit` (ctest, CPU, green here) | default 0 vs fork's 32; report vs abort; MTP-only hook |
| `pr/5-prefill-timer` `0591c49` | server: slice prefill by an ITL deadline (FLASH_PF_TIMER) | `df5f18d` | `ecfd524`(PF-TIMER hunks only; `6af04da` is the measurement, no code) | 3 | +62/−11 | no unit test; `py_compile` green | burst gate missed (−0.7 %, p50 +1 %); needs n≥6 on two load points |
| `pr/6-agentload` `8bd7b8a` | bench: agent load harness | `df5f18d` | created in `736d325`, final file taken from the branch tip (later touch-ups up to `b39ac33`) | 1 | +1993 | `--self-test` (180 checks, green here) | is a foreign harness acceptable upstream? |

`pr/2`, `pr/3`, `pr/4` **contain PR-1 as their first commit and one own commit on top** (2 commits each):
on bare `df5f18d` their hunks patch PR-1's `seg_rows`/row plan and do not apply (the plan says so in §1.2
and §2.1). `git diff pr/1..pr/<n>` is the reviewable PR; `git diff df5f18d..pr/<n>` is what lands after
PR-1. If they must be literally cut from `df5f18d` they would have to carry PR-1's code and stop being
separate PRs. `pr/1`, `pr/5`, `pr/6` are single commits from `df5f18d`.

## What each branch contains

**pr/1-wide-verify — 64-row verify, the mechanism everything else builds on.**
`flash.h` (MAXM 64, MAXP 64, `kMaxStepOut` + `static_assert`, `kMaxSlots` 32, `IDX_TAIL` 128,
`kLkWords` 1+64, 64-bit `nf_check`/`take_nf`), `flash.cu` (nt ladder 5..8, FX MoE CHECK, per-row
`k_argmax_conf_final`, `k_lk_agree` 128, per-device `dn_g_attrs`, `k_moe_dn_g` dynamic smem,
`FLASH_HC_DEC_MAX` default **32**, `flush_y` follows `hc_dec_max`), `flash_kernels.cuh` (row lists in two
32-row passes, job strides), `flash_batch.cuh` (`k_bmeta` on MAXM threads, 64-row accept clamp),
`flash_capi.cpp` (64-bit fault masks, clamp to the caller's 64-int stride, row clamp for R rounds, CHECK),
`flash_pp.cpp` (64-bit nf mask, `seg_rows` plan), `lk_budget.h` (`SegRows seg_rows` only),
new `flash_ycond.h` and `step_budget.h`, two CPU tests, two CMake names.

**pr/2-evrows-budget — row budget by value.** `lk_budget.h`: `cap()` equal share (was "max of the rest"),
new `row_ceiling()` (`nrun*(kb+1)+14`), new `alloc_rows()` (plain rows first, slack by value, water-fill);
`flash_pp.cpp`: the EVROWS block in `bg_task` (default **1**, skipped unless `FLASH_PP_LOOKUP`, which is
now **0** in that path); `tests/lk_budget_unit.cpp` extended.

**pr/3-batch-invariant — one switch for row-count independence.** `flash.cu` only:
`batch_invariant()` + pins of `dn_fx_`, `qd_mint`/`kv1_dec`, `g_rows_min`, `dn_fx_` and 11 named
refusals. One deviation from the fork: the `FLASH_HC_DEC_MAX` read in the switch uses the same default (32)
as the decode path, so the switch refuses instead of silently degrading — the user must set
`FLASH_HC_DEC_MAX=64` to turn it on.

**pr/4-drafter-guards — warmup + width guards.** New `flash_guards.h` (per worker/slot/drafter window,
warn by default, `FLASH_DRF_WARM_STRICT=1` aborts), `FLASH_DRF_WARM` default **0** (plan §2.2; the fork
ran 32), include in `flash.cu`, the `batch_finish` hook on the **MTP** chain only (`has_mtp_ &&
bnseg_ == 1`), the CPU test and its CMake name.

**pr/5-prefill-timer — prefill by ITL deadline.** `flash_capi.cpp`: `FLASH_PF_TIMER`, slice cap
(`FLASH_PF_SLICE`=2048, floor `PFM`), busy micro-batch capped to the slice; `flash_pp.cpp`: the decoder
share window is 0 while the timer runs; `server/app.py`: `pf_timer`, `itl_s`, `slice`, `itl_due()`,
one round per due slice, no time share. `PF_ITL_MS=120`, `PF_SLICE=2048`, `PFM_ROWS=512` added next to
`PASS_BOUND_CHUNK`.

**pr/6-agentload — the harness.** `bench/agentload.py` only, byte-identical to the branch tip; `--self-test`
green.

## Conflicts during the cut, and how they were resolved

- **pr/1, `9d9739d`** — `flash_pp.cpp` conflicted: the commit's 64-bit `nfa`/`rmask` hunks sit next to the
  fork-only `rows_live`/`lq`/`rows_persist` block, which is not upstream. Resolved by keeping the upstream
  lines and applying only the 64-bit mask change (two hunks). `lk_budget.h` and `tests/lk_budget_unit.cpp`
  conflicted because the commit also carries the PR-2 `cap` change: both files were dropped from PR-1.
  All `docs/`/`bench/` modify-delete conflicts (`CHECKPOINT`, `WIDE64`, `GUARDS`, arms) were dropped.
- **pr/1, `6b4c232`** — `flash_pp.cpp` conflict: the commit carries the EVROWS block (PR-2). PR-1 keeps only
  its one-line `flash.cu` guard and drops `flash_pp.cpp`/`lk_budget.h` for this pick.
- **pr/1, `48cbd44`** — `flash_dfl.cuh` conflicted (guard wiring for the DFlash2 block, PR-4's file):
  dropped. Its `batch_finish` guard hunk was also dropped by hand, leaving the `k_accept_b` 64-row clamp
  (which is the "overwrite the neighbouring slot" fix) and the `flash_capi` CHECK.
- **pr/1, `3f8d124`** — conflicts in `flash_pp.cpp`/`lk_budget.h` are the EVROWS2 half of the commit
  (rejected, §6 of the plan): both dropped; only the `flash_capi` row clamp was kept.
- **pr/1, `f9b65c6`** — `CMakeLists.txt` conflict (the commit adds six tests): resolved to the upstream test
  list plus `step_budget_unit yflush_unit`; `flash_guards_unit`, `tests/lk_budget_unit.cpp`,
  `test_flags_registry.py` and the `Dockerfile` line were dropped (PR-4 / PR-2 / §2.5).
- **pr/2** — no git-level conflict was recorded because the branch was assembled from the same commits'
  file-restricted hunks; some work needed hand-porting: `cap`/`alloc_rows`/`row_ceiling` are written
  against the fork's `lk_budget.h`, and `5f513cf`'s default flip was applied with the plan's §4.4
  `FLASH_PP_LOOKUP=0` requirement. The first `alloc_rows` test expectation was wrong
  (`cap(64,4,2)` is 13, not 14) — fixed after running the test. `tests/pp_bg_unit.cpp` was **not** taken:
  it tests the fork-only `lkb::bg_after_step`/ROWSLIVE, which is not upstream; the property tests for
  `cap`/`row_ceiling`/`alloc_rows` are in `lk_budget_unit` instead (the `alloc_rows` block is written here,
  because `f9b65c6`'s additions in that file are EVROWS2).
- **pr/3** — only the `docs/WIDE64.md` modify-delete conflict; `flash.cu` applied cleanly. One adaptation:
  the `FLASH_HC_DEC_MAX` default inside `batch_invariant()` was aligned with PR-1's 32.
- **pr/4** — not a cherry-pick: the three guard commits are interleaved with DFlash2-PP work in the same
  hunks, so the header/test were taken from the branch tip (including `401ff0f`, the post-plan
  warn-not-abort fix) and the hook was re-written for the MTP chain. Changes made while doing that:
  `[[noreturn]]` removed from `fg_warm_fail`/`fg_width_fail` (the warn path returns), `FLASH_DRF_WARM`
  default 32 → **0**, the test sets `FLASH_DRF_WARM=32` and `FLASH_DRF_WARM_STRICT=1` for its scenarios.
  Dropped: the `dfl_next` hook and the `dfl_batch` width check (both need the DFlash2-PP function shape
  and `bn_step`/`bn_kd` fields, which are not upstream) — flag it in the PR body as a deliberate limit.
- **pr/5** — could not be cherry-picked at all on `df5f18d`: `ecfd524` carries the fork-only
  `FLASH_PF_ROUND` scaffolding in the same functions (`pf_round`, `rounds_now`, `join_cap`, the
  `turns` block), and that design is rejected. The branch was rebuilt from the PF-TIMER hunks only; the
  PF_ROUND half is absent. `server/app.py` compiles; the engine side was not built.
- **pr/6** — none.

## Verification (run here, on the branches)

- `pr/1`: `yflush_unit` "ok (the pre-48cbd44 rule breaks the split-path invariant on 241 table rows)";
  `step_budget_unit` "ok".
- `pr/2`: `lk_budget_unit` "ok" (cap/row_ceiling/alloc_rows properties).
- `pr/4`: `flash_guards_unit` "ok".
- `pr/6`: `--self-test`: "180 checks passed (no server, no GPU)".
- `pr/3`: no CPU-reachable test; `pr/5`: `python3 -m py_compile server/app.py` ok.
- Not done anywhere: `docker build --target test .`, the CUDA build, and the GPU arms. That is the
  mandatory human step before any of these goes out (§4.3 of the plan).

## The one branch that is riskiest to send upstream

**`pr/2-evrows-budget`.** It is the only PR whose code changes the plan of *every* multi-slot launch even
with its new flag **off** (`cap()` swaps "maximum of the rest" for an equal share; `lk_budget_unit` pins
the new values, so the change is visible). The plan itself (R2-2) says upstream will ask for an arm that
isolates `cap()` alone, and the branch does not contain one. Its honest evidence is +3.4 % at a fixed
width, +1.20 % under saturation and 0 by goodput; the +22.6 % is an underload artifact and is not claimed.
`pr/1` carries the *biggest* open question instead (R1-1: `seg_rows` inverts upstream's deliberate
`b.lim = k`, and the confirming experiment was never run) — it is a question to answer in the PR body, not
a reason to hold the branch, but it will be the first thing a reviewer asks.

## Comment ban pass (14:40, the same day)

Владелец ввёл правило: наш код не содержит комментариев (`docs/COMMENT-POLICY.md`, `AGENTS.md`).
Все шесть веток переписаны: из диффов удалены комментарные спаны, задевавшие добавленные строки —
**868 комментарных строк** по шести диффам (169 в самом pr/1), ~30 % добавленного. Сообщения коммитов не
трогались; стек тот же (pr/2..pr/4 — по одному своему коммиту на tip pr/1).

Новые tip'ы: `08cd371` pr/1, `3fe1fdb` pr/2, `2f8f668` pr/3, `db391fb` pr/4, `0591c49` pr/5, `8bd7b8a` pr/6.
Свой дифф: pr/1 12 файлов +335/−100, pr/2 +134/−4, pr/3 +36/−2, pr/4 +189/−1, pr/5 +62/−11, pr/6 +1993.
Проверка: `python3 bench/w64/no_comments.py df5f18d..<branch>` → OK на всех шести.

Инцидент по пути: C-лексер съел `#`-комментарии в `CMakeLists.txt` (233 → 107 строк) — гейт это поймал
на первой же сборке (`Parse error. Function missing ending ")"`); CMakeLists восстановлен из прежнего tip,
а чекер и стриппер теперь знают CMake-синтаксис (`#` до конца строки, вне кавычек).
