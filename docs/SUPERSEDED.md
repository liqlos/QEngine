# SUPERSEDED — слитые и удалённые документы

## 2026-12-14 — external references merged into docs/REFS.md

12 файлов слиты в один `docs/REFS.md` (259 строк, 160 URL: §1 upstream-состояние, §2 12 статей, §3 PR-скан,
§4 новизна, §5 реестр) и удалены из дерева. Ни одна ссылка не потеряна: §1–§4 держат ссылки, меняющие решение,
§5 — полный реестр остальных (URL + дата).

| deleted file | content | merged into |
|---|---|---|
| REF-SEPPIA-WIDE.md | seppia PR #75: zero-VRAM wide suffix verify, AIMD T=16..128, checkpoint | REFS §3 (row), §4 (contradiction a) |
| REF-STRATA-PP.md | Strata DFlash2 on PP split: tap transport, mapped meta, graphs | REFS §3 (#9141, #7861), §5 (strata rows) |
| REF-STRATA-WIDE64.md | Strata PR #8725 Wide-64: bit-exact evidence, window cost | REFS §5 (#8725, #8860, #8684/#3702/#8707 issues) |
| REF-STRATA-BATCH.md | Strata batched stack #7815…#9141 for sm_86 | REFS §3 (#9141, #9420, #7861), §5 (strata rows) |
| REF-SPEC-POLICY.md | batch-aware spec policy on 2×3090: P1/P2, vLLM/SGLang policies | REFS §2 (P1–P3, P6), §4, §5 (vllm/sglang rows) |
| REF-SCHEDULER.md | scheduler for agent load: prefill passes, admission, fairness metrics | REFS §5 (Sarathi, Duru, Agentic Coding, llm-d, SGLang args) |
| REF-CHECKPOINTS.md | A-KF vs A-INT6 checkpoints: what is verified, what to re-measure | REFS §5 (HF cards, upstream docs) |
| UPSTREAM-STATE.md | what v2.3.0 has, what is fork-only, rebase options | REFS §1 (whole section) |
| UPSTREAM-LOOKUP-GAP.md | why upstream loses lookup drafts (code quote, numbers, R1) | REFS §1 (code quote, table, confirming-run status) |
| NOVELTY.md | what of six ideas is already taken; D1 niche | REFS §4 (whole section), §5 (paper rows) |
| PAPERS-FRONTIER.md | 24 papers, assumption matrix, five holes | REFS §2 (12 decision papers) + §5 (remaining papers) |
| FRONTIER-SCAN.md | 26 hits / 5 mechanisms / 4 dead ends, 45-day engine scan | REFS §3 (21 rows), §5 (engine rows) |

## 2026-12-14 — bench harness + measurements merged into docs/BENCH.md

7 файлов слиты в один `docs/BENCH.md` (259 строк: §1 харнессы, §2 шум/MDE, §3 goodput, §4 стоимость шага,
§5 паритет, §6 топология, §7 где лежат числа) и удалены из дерева.

| deleted file | content | merged into |
|---|---|---|
| RESULTS.md | снимок данных ветки: миграция 3-way, лестницы ширины, DFlash2, паритет, гейт тестов | BENCH §3–§5 (числа и ссылки на армы); лестницы tok/s — W64.md |
| BENCH-STATS.md | повторы, рандомизация, CI, Welch+bootstrap, MDE, правило вердикта | BENCH §2 (и §3 — применение) |
| BENCH-AGENTLOAD.md | goodput-харнесс: задачи/проверки, протокол A/B, минимумы выборки, ловушки | BENCH §1, §2, §3 |
| SM86-PROFILE.md | стоимость шага: фиты, колено строк, доля PP, что не измерено | BENCH §4 |
| PARITY.md | что сравнивает parity.py, 4/4 и 12/20, near-tie на токене 76, границы | BENCH §5 |
| TOPOLOGY-PLAN.md | PCIe-факты, P2P tax 114, ориентация стадий, стоимость границы PP | BENCH §6 |
| bench/w64/README.md | механика ab.py, env, корпус, results/, дефекты скриптов | BENCH §1, §7 |

Остались ссылки на удалённые файлы (чужая зона, не правились; проверено после слияния wide-64):
`docs/REPORT-FOCUSED.md`, `docs/PLAN-STATUS.md`, `docs/REVIEW-DFLASH2-PP.md`, `docs/REVIEWER-FEEDBACK.md`,
`docs/PREFILL-SCHED.md`, `docs/SM86-KERNELS.md`, `bench/w64/topo.sh` (комментарий -> bench/w64/README.md).

## 2026-12-14 — wide-64 merged into docs/W64.md

11 файлов wide-64 сведены в один [W64.md](W64.md) (254 строки: §1 итог, §2 механизм шага, §3 потолок строк,
§4 дефекты, §5 бюджет строк EVROWS, §6 batch-invariant, §7 открытые вопросы, §8 что осталось в других
документах) и удалены обычным `rm` — история остаётся в git. Все числа, не вошедшие в W64.md, лежат в
документах из §8 (`BENCH.md`, `REVIEW-*`, `PLAN-STATUS.md`); сырые артефакты — `bench/w64/results/*.json`.

| deleted file | content | merged into |
|---|---|---|
| WIDE64.md (62 KB) | главный отчёт: ширина, паритет, DFlash2 в PP, AIMD, все замеры | W64 §1–§8 (DFlash2/AIMD/миграция — §8) |
| W32-COLLAPSE.md (30 KB) | почему W32 даёт меньше принятых на шаг: `lookup_share`, бинарный план, артефакт `match_mean` | W64 §2 (план, драфты, четыре стража), §3 notes |
| ROW32-BUG.md (30 KB) | разбор 33-й строки: `NT_LAUNCH` = 4 тайла, accept 31/32 до `k_bmeta` | W64 §4 (`NT_LAUNCH`), §3 note (569.0) |
| ROW32-ACCEPT.md (17 KB) | приёмка выдаёт только `otok`; m31/m32/m40 испорчены одинаково | W64 §2 (контракт приёмки), §3 note, §4 |
| ROW32-DRAFT.md (24 KB) | родословная `svt_`/`bvt_`, мёртвый хвост при защёлкнутом плане | W64 §2 (драфты), §7 п. 4 |
| ROW32-ATTN.md (16 KB) | негативный результат: attention/indexer/KV строки не тайлят | W64 §4 notes (`IDX_TAIL`) |
| ROW32-PROBE.md (32 KB) | план однопрогонной локализации строки 32 (5 host-side чтений, env `FLASH_ROW32`); прогон не делался | W64 §4 notes (план остался невыполненным, проверкой стал паритет) |
| ROW64-CEILING.md (27 KB) | второй потолок 41/49, R0 (границы 48 нет), FX-ветка, кандидаты B5/B6 | W64 §3 (40..49), §4 (FX MoE), §6 (B5/B6) |
| HC-EPILOGUE.md (21 KB) | HC не виноват: 41/45 чисты при NT=6, порога нет — вероятность | W64 §3, §6, §7 п. 5 |
| BATCH-INVARIANT.md (40 KB) | `FLASH_BATCH_INVARIANT=1`: что пинит, 11 отказов, −5.6 %, 49 = 2/4 | W64 §6 целиком |
| WIDE-BATCH-POLICY.md (42 KB) | 44 % бюджета простаивает, политика по ценности, 1×64 против 4×14 | W64 §5 целиком |

Карта старых адресов (их ещё цитируют другие документы):

| old address | now |
|---|---|
| `WIDE64.md` §5.1, §5.2, §9, §9.1–§9.6 | `W64.md` §3 (таблица потолка) + §3 notes |
| `WIDE64.md` §7.1, §7.2 | `W64.md` §4 (дефекты), §3 notes (лестница, экономика) |
| `WIDE64.md` §7.3 (AIMD) | `W64.md` §1 (строка статуса) + `REVIEW-AIMD.md` |
| `WIDE64.md` §6, §7.4, §8.1 (DFlash2 в PP) | `W64.md` §7 п. 3 + `REVIEW-DFLASH2-PP.md` |
| `WIDE64.md` §8.2 (адаптивная ширина) | `W64.md` §1 (строка AIMD) |
| `ROW64-CEILING.md` §0.1, §R1b, §R2, §R3 | `W64.md` §3 (40..49) и §6 (B5/B6), §4 (FX MoE) |
| `BATCH-INVARIANT.md` §3, §5, §6 | `W64.md` §6 (целиком) |
| `WIDE-BATCH-POLICY.md` §1.4, §2.2, §3 | `W64.md` §5 (целиком) |

Ссылки на удалённые файлы остаются в 11 документах: CHECKPOINT, DEAD-ENDS, DFLASH2-PP-BATCHED, DRAFTER-ZOO,
FRESH-PAPERS, MIGRATION-2.3.0, PLAN-STATUS, REPORT-FOCUSED, REVIEW-DFLASH2-PP, REVIEW-W64, SM86-KERNELS.
Их надо перевести по карте выше. `RESULTS.md`, `PARITY.md`, `SM86-PROFILE.md`, `BENCH-STATS.md`,
`BENCH-AGENTLOAD.md`, `TOPOLOGY-PLAN.md` и `bench/w64/README.md` слиты в `BENCH.md` отдельным мержем
(docs-merge-bench); W64.md §8 уже ссылается на BENCH.md, а не на них.
