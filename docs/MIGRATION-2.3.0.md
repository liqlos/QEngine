# Миграция форка на QEngine v2.3.0 (этап 0A)

Дата: 2026-12-13. Worktree: `/home/aleksei/Projects/homelab/ai/qengine`, ветка `integrate/2.3.0`.

## 1. Исходное состояние

| | |
|---|---|
| Наш форк | ветка `homelab`, HEAD `4a328d6` («merge feat/vram-idle»), 184 коммита от базы |
| База форка (merge-base) | `5a8f041` — «README: Hall of Fame», то есть v2.2.0 + два fix-коммита, а не сам тег v2.2.0 |
| Upstream | tag `v2.3.0` (`3e68093`) → commit `df5f18d2f4c32adc73c4c0790882c4b6ea7a4cf5` |
| Дельта релиза | 60 файлов, +4383/−488 (`git diff 5a8f041 df5f18d`) |
| Наша дельта | 103 файла, +10149/−160 (`git diff 5a8f041 homelab`) |
| Незакоммиченное | нет ни в одном из двух рабочих деревьев (`qengine-pp-lookup`, `qengine-kvram`) |
| Резерв | ветка `backup/homelab-pre-2.3.0` = `4a328d6`, worktree `/data/qe-wt/homelab-old` |

Дополнительные рабочие деревья: `qengine-kvram` (`feat/pp-kv-ram-2.1`, KV в RAM — в миграцию не входит),
`/data/qe-wt/up230` (чистый v2.3.0), `/home/aleksei/Projects/homelab/ai/qengine` (миграция).

## 2. Статус наших PR (проверено 13.12.2026 через `gh`, не по снимку в задании)

| PR | Состояние | Голова | Вывод |
|---|---|---|---|
| #124 `pr/pp-lookup` | **CLOSED** | `fa42f98` | maintainer 13.12 подтвердил включение `ba7b768` + `a707e7a` (счётчики по применённым шагам) + `fa42f98` (круговое окно скана после wrap) в 2.3.0; закрытие — следствие политики «один squash-коммит на релиз», а не отказа. Повторно не переносим, проверяем semantic parity в коде релиза |
| #125 `pr/corpus-persist` | OPEN | `874199e` | в форке семантика уже есть (`server/corpus_store.py`, `QE_CORPUS_FILE`, .bak-поколения, обрезка рваного хвоста, граница 70 % кольца, ограниченное ожидание flush) — перенесена без изменений |
| #126 `pr/return-order` | OPEN | `4fdca41` | в форке есть (`server/return_pred.py`, `FLASH_RETURN_ORDER`, `FLASH_EVICT_MIN_IDLE_S`); по умолчанию выключен |

Локальные ветки `fork/pr/*` не являются предками `homelab` (они срезаны с 2.1.0 для upstream), но их
семантика в форке уже была — поэтому переносилась не ветка, а текущий код форка.

## 3. Слияние

`git merge refs/qengine-upstream/v2.3.0` в ветку от `homelab`. Merge, а не rebase: 184 коммита с
внутренними merge-коммитами (`feat/evict-floor-wait`, `feat/lookup-budget`, `feat/vram-idle`), rebase
переписал бы опубликованную историю. Конфликтов 12 файлов / ~800 строк.

| Файл | Решение |
|---|---|
| `CMakeLists.txt` | объединение списков unit-тестов (наши `lk_shadow/pp_bg/staging/pin_stats/vram_idle` + upstream `gemm_tune_key`) |
| `server/app.py` | объединение полей `/api/stats` (`host`, `vision`) |
| `src/flash/flash.h`, `flash_pp.h` | наши комментарии и поля `live_seen`/`rows`; из релиза взято поле `BgSlot::lim` |
| `src/flash/flash.cu` | наша аллокация кольца корпуса при выключенных черновиках; из релиза — строка старта с указанием режима и двухсловный `corpus_head` (`w[0], w[1]` = голова и заполненность) |
| `src/flash/flash_seq.cu` | из релиза: `corpus_head()` с `cudaSetDevice` и `max(head, fill)` (наш вариант читал только голову и занижал заполненность после wrap); наши комментарии сохранены |
| `src/flash/flash_batch.cuh` | из релиза: `scan_win(cn[0], ring, scan_cap)` и условие `cuse` без `cfill_`; наш `FLASH_LK_CORPUS_CIRC` остался только в `flash.cu` (нужен `lkb::Ring::head(bool)`) |
| `src/flash/flash_pp.cpp` | наши `FLASH_PP_ROWSLIVE`/`FLASH_PPB_ROWS_PERSIST`/`FLASH_PPB_REBALANCE`; из релиза взяты условия `room_stop`/`park` по `max(k+1, rows)` (наш вариант с `k+3` преждевременно снимал стоп при длинных строках) |
| `src/flash/flash_capi.cpp` | всё наше (`FLASH_PP_LK_LOG`, жёсткий лимит строк `lkb::cap`, `pin_stats`/`lk_shadow`) |
| `src/lk_budget.h` | из релиза `ScanWin/scan_win/scan_pos/Ring/cap/fit`; наши `rebalance`, `draft_rows`, `long_pick`, `live_rows`, `live_step`, `seg_rows`, `bg_after_step`; `Ring::head(bool)`/`size_word(bool)` — надмножество релиза |
| `tests/lk_budget_unit.cpp`, `tests/ring_fuzz_unit.cpp` | наши тесты (плюс детерминированные 3000 раундов из релиза в `ring_fuzz`) |

## 4. Что уже вошло в upstream (не переносилось повторно)

`ba7b768` PP lookup + корпус на стадиях, `a707e7a` счётчики по применённым шагам, `fa42f98` круговое окно
скана; строка старта про режим lookup; двухсловная голова корпуса. Проверено в коде релиза:
`src/lk_budget.h` (ScanWin/Ring/cap/fit), `src/flash/flash_seq.cu` (`corpus_head`), `src/flash/flash_batch.cuh`
(`k_lk_scan_c_b`, `k_lk_pick_b`), `src/flash/flash_pp.cpp` (`currows`).

## 5. Что осталось локальным (полный список — diff `v2.3.0..68e7021`)

- бюджет строк персистентного конвейера: `FLASH_PP_ROWSLIVE`, `FLASH_PPB_ROWS_PERSIST`, `FLASH_PPB_REBALANCE`,
  `lkb::{draft_rows, long_pick, live_rows, live_step, seg_rows, bg_after_step, rebalance}`;
- `FLASH_LK_CORPUS_CIRC` (окно кольца корпуса без кручения);
- корпус ответов (#125): `server/corpus_store.py`, `QE_CORPUS_FILE`, `.bak`-поколения, ротация, cutoff хвоста;
- порядок выселения по прогнозу возврата (#126): `server/return_pred.py`, `FLASH_RETURN_ORDER`, `FLASH_EVICT_MIN_IDLE_S`;
- VRAM в простое (`FLASH_VRAM_IDLE_MS`) и счётчики `vram[]` в `qe_par_info`;
- `FLASH_EC_KEEP_MB` (слоты экспертного кеша в свободной VRAM стадии);
- теневая статистика lookup (`src/lk_shadow.h`, `FLASH_LK_SHADOW*`);
- серверная производительность: outbox-цикл, GIL, `QE_EFFORT_TAIL`, пин системного промпта, `PROMPT_DIVERGED`,
  `[hoststats]` и блок `host` в `/api/stats`;
- KV: конечное состояние после `drop_rows`, форк наследует конечное состояние родителя, pending finish;
- слоты: защищён только новейший диалог сессии, 503 с `Retry-After` при отсутствии места;
- инструменты: `bench/{lookup,memexp,stress,compare}`, `tools/port_bench.py`, `tests/*` (наши).

## 6. Сборка и проверки

    docker build -t qengine:2.3.0-mig-test --target test --build-arg VISION=0 --build-arg CUDA_ARCHS=86 \
        --build-arg REVISION=68e7021 .          # 30/30 ctest, 19/19 python в образе
    docker build -t qengine:2.3.0-mig --build-arg VISION=0 --build-arg CUDA_ARCHS=86 --build-arg REVISION=68e7021 .

- `ctest`: 30 тестов, из них наши `lk_budget_unit`, `lk_shadow_unit`, `pp_bg_unit`, `staging_unit`,
  `pin_stats_unit`, `ring_fuzz_unit`, `vram_idle_unit` — все проходят;
- python в образе: 19/19 (список Dockerfile);
- наши дополнительные python-тесты вручную: 18/21; `test_vram_idle`, `test_busy_refused`, `test_admit_deadline`
  требуют `models/Qwen3.8-Flash-Next-QE-INT4/tokenizer.json`, которого на машине больше нет → **NOT RUN**, не регрессия;
- базовая сборка sm_86 для обеих карт: `[qflash] CUDA: build archs 86 ... GPU0 sm_86 native, GPU1 sm_86 native`.

## 7. Baseline (три версии, PP2 INT6, split 23/17, 4 места)

Образы: `qengine:homelab-4a328d6` (старый форк), `qengine:2.3.0-up` (чистый релиз, dsv4/gptoss не собирались),
`qengine:2.3.0-mig` (миграция). Замеры — `bench/w64/` (см. `docs/WIDE64.md`, раздел «Измерения»).

Инфраструктура (общая для всех трёх): GPU0 = PCIe 3.0 x4 (8 GT/s, обучено 8.0), GPU1 = PCIe 4.0 x16,
P2P `rank 0-1:1` есть, `host_link_gbps = 2.8`, NVLink нет. Это важно для DFlash2: пересылка tap-строк идёт
по x4 на стадию 0.

## 8. Откат

    git -C ~/Projects/homelab/ai/qengine-pp-lookup worktree list
    docker run ... qengine:2.2.0-vision-lk7e        # прод не менялся (образ и ветка homelab те же)
    git branch -D integrate/2.3.0 feat/w64-pp       # миграция и W64 живут только в /home/aleksei/Projects/homelab/ai/qengine

Прод (контейнер `gpu-broker-qengine`, образ `qengine:2.2.0-vision-lk7e`, ветка `homelab`) не изменялся:
миграция и W64 — отдельные ветки в отдельном worktree, push не выполнялся.
