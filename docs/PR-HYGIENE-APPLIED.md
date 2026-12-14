# PR hygiene applied: pr/1..pr/4 against df5f18d

Date: 2026-12-14. Base df5f18d (QEngine 2.3.0). Edits were made in per-branch worktrees under /tmp/hyg and
committed into each branch: pr/1 amended, pr/2..pr/4 rebased onto the new pr/1 and amended. pr/5 and pr/6 are
not in the must-fix list below and are untouched. Subjects are unchanged on all four branches.

Verification: `git diff <old-tip> <new-tip> --stat` shows only the listed files (on pr/2..pr/4 the pr/1 delta
comes with the stack); the CPU tests (step_budget_unit, yflush_unit, lk_budget_unit, flash_guards_unit) were
built with g++ -std=c++20 and pass.

## pr/1-wide-verify: 27455f5 -> 2c689ff (1 commit, subject unchanged)
- src/flash/step_budget.h:11-13: dropped the false "the engine includes this header from flash.h"; it now says
  the CPU test includes it and the engine keeps the same two numbers as MAXM / kMaxStepOut in flash.h.
- src/flash/flash_ycond.h:7-11: replaced "MAXM and hc_dec_max are the same number by default" with MAXM 64 vs the
  default hc_dec_max 32, the 33..64-row window, and why the default arm never saw it (FLASH_HCW=0 flushed via !fuse).
- src/flash/flash.cu:9 include; :6988-6991 hc_read takes hcs/mid/flush from ycond::plan, with
  `const int hc_dec_max = ycond::ceiling(hc_dec_raw, MAXM)`; :7003-7004 `if (yc.flush)` / `if (yc.mid)`.
  This is the same hunk as feat/w64-pp:7083-7101.
- src/flash/flash.cu:8514: finished the truncated CHECK ("...is an m <= 32 path: set FLASH_MOE_DN_FX=0 or keep m <= 32").
- src/flash/flash.h:119-120: "128 >= 4 + MAXP = 68"; dropped the stale "(48 at 44 rows)".
- src/flash/flash_kernels.cuh:5963: "(one lane per row, 32 rows a pass keeps the row order ...)".
Diffstat 27455f5->2c689ff: flash.cu 14, flash.h 4, flash_kernels.cuh 2, flash_ycond.h 9, step_budget.h 5
(5 files, +20/-14). step_budget_unit ok, yflush_unit ok.

## pr/2-evrows-budget: 2b29e28 -> ac1ed86 (2 commits, subject unchanged; rebased on 2c689ff)
- src/flash/flash_pp.cpp:1145-1150: removed the three arm-statistics lines and the self-refuting sentence
  ("the +22.6 % aggregate ... is not claimed here"); the "On by default" claim is replaced by "Off by default
  in this branch: the block also needs FLASH_PP_LOOKUP=1, and evlk below defaults to 0".
- src/flash/flash_pp.cpp:1166-1168: the step stride is kMaxStepOut, not the literal 64.
Diffstat 2b29e28->ac1ed86: flash_pp.cpp +4/-6 plus the pr/1 delta in five files (6 files, +24/-20); lk_budget.h
and tests/lk_budget_unit.cpp are unchanged. lk_budget_unit, step_budget_unit, yflush_unit ok.

## pr/3-batch-invariant: ee59d81 -> 2abd504 (2 commits, subject unchanged; rebased on 2c689ff)
- src/flash/flash.cu:434-438: "One switch for every row-count-dependent choice" is corrected: the switch sets what
  it can and refuses the rest by name; the HC family follows FLASH_HC_DEC_MAX, so the mode also needs
  FLASH_HC_DEC_MAX=64 and aborts at start without it.
- src/flash/flash.cu:442-445: dropped "(the tree calls the two layouts bit-identical; pinning costs the 16-row
  case +0.5 %)"; the bullet now states only "one attention layout for every decode row count".
- src/flash/flash.cu:447-449: the HC bullet is marked "required, not pinned: ... a lower value is refused at start".
Diffstat ee59d81->2abd504: 5 files, +27/-20; flash.cu +16/-11 (the pr/1 delta +9/-5 plus this comment edit +7/-6).

## pr/4-drafter-guards: 41a5abd -> 564dea3 (2 commits, subject unchanged; rebased on 2c689ff)
- src/flash/flash_guards.h: removed the dead API (fg_width_check + fg_width_fail, fg_warm_reset, fg_warm_forget):
  nothing in pr/4's engine called them, and the fg_width_check call site lives in fork-only dfl_batch. The header
  docstring (:1-16) now describes one warmup guard; the nine references to the non-existent docs/DEAD-ENDS.md and
  docs/GUARDS.md are gone, and the only doc pointer left (docs/advanced.md, Tuning) exists in upstream.
- src/flash/flash_guards.h:68-73,99,102-104: fg_warm_fail/fg_warm_note take file/line from the call site, and
  FG_WARM_NOTE(...) supplies __FILE__/__LINE__; the diagnostic now names the caller (checked: the test prints
  tests/flash_guards_unit.cpp:57 where it used to print flash_guards.h:80).
- src/flash/flash.cu:83: the include comment says one guard, not two.
- src/flash/flash_batch.cuh:1136: the engine call goes through FG_WARM_NOTE.
- tests/flash_guards_unit.cpp:1-2,48-124: the tautological "180f71c contract" case is deleted (planned and kd
  were the same std::min expression and its `fires` column decided nothing), together with the tests of the
  removed functions; the remaining scenarios use FG_WARM_NOTE.
- Commit body: the bullet claiming fg_width_check() ships is replaced by "the width guard's call site (dfl_batch)
  is fork-only, so only the warmup guard ships"; the subject is untouched.
Diffstat 41a5abd->564dea3: 8 files, +69/-146 (flash.cu 16, flash.h 4, flash_batch.cuh 2, flash_guards.h 83,
flash_kernels.cuh 2, flash_ycond.h 9, step_budget.h 5, tests/flash_guards_unit.cpp 94). flash_guards_unit ok.

## Not done (outside the enumerated must-fix list)
- pr/5-prefill-timer (20af876) and pr/6-agentload (a969ece): unchanged; their doc must-fixes
  (server/app.py:1362-1364; bench/agentload.py:1) were not in the list.
- pr/1 doc must-fix 2 (the tests pin 64 / kStride as literals) was not in the list; the tests are unchanged.
- The minor items of pr/2/pr/3/pr/4 (lk_budget.h numbers, the startup banner numbers, the second flag defaults,
  getenv/atoi, the vLLM/SGLang URLs, the include placement, the drafter id) were left alone.
- feat/w64-pp: this pass made no commit, no rebase and no checkout of it; HEAD is still feat/w64-pp and the only
  worktree change is this untracked report. Note: the tip was c27a517 when the task started and had already become
  7d4c76c (round 27, 10:53:51) when the first worktree was created - that move is the tree owner's, not this pass's.
