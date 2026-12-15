## Состояние на 20:45 (раунд 2)

- Ширина: **64 строки** работают (dynamic shared memory в `k_moe_dn_g`), unit-gate 30/30, сборка `qengine:w64-64-run`.
- Замеры 64 vs 44: `repeat` 730/850 против 215/75, `edit2` 736 против 875, `edit` 871 против 928 (W32 — оптимум).
- Паритет: детерминизм 4/4, влияние раскладки VRAM 4/4, расхождение даёт только сам lookup-путь (0/4 на fresh/tool),
  копирующие сценарии совпадают 4/4 на всех ширинах.
- DFlash2: вес скачан (`/data/dflash2`, 753 МБ, имена совпадают), гейт `flash_dfl.cuh:798` не пускает в PP,
  PP 20/20 с драфтером бит-в-бит равен MTP; `FLASH_PAR=tp` на стенде не стартует.
# Checkpoint: миграция 2.3.0 и Wide-64 (13.12.2026)

Короткий файл состояния. Подробности — `docs/MIGRATION-2.3.0.md` (этап 0A) и `docs/WIDE64.md` (ширина проверки).

## Где мы

| | |
|---|---|
| Worktree | `/home/aleksei/Projects/homelab/ai/qengine` |
| `integrate/2.3.0` | `68e7021` — migration-only (родители `4a328d6` + `df5f18d`) |
| `feat/w64-pp` | от `68e7021`; правки ширины (44 строки), см. ниже |
| Старый форк | `4a328d6` = `backup/homelab-pre-2.3.0`, worktree `/data/qe-wt/homelab-old` |
| Upstream | `df5f18d` = `refs/qengine-upstream/v2.3.0`, worktree `/data/qe-wt/up230` |
| Образы | `qengine:2.3.0-mig-test`, `qengine:2.3.0-mig`, `qengine:2.3.0-up`, `qengine:homelab-4a328d6`, `qengine:w64-dev` |
| Прод | не тронут: `qengine:2.2.0-vision-lk7e`, ветка `homelab`, split 23/17, 4 места |

## Сделано

1. 0A: миграция (merge, 12 конфликтных файлов, таблица решений — в отчёте), сборка, 30/30 ctest, 19/19 python
   в образе; наши доп. тесты 18/21 (3 требуют отсутствующего токенизатора Qwen3.8 — NOT RUN).
2. Аудит ширины: `MAXM` = строки запуска = слоты, `MAXP` = строки forward, маски 32-битные, `IDX_TAIL`,
   `kLkWords`, лимиты 32 в матчинге, бюджет строк `lkb::cap/fit` — карта в `docs/WIDE64.md`.
3. Ширина 44 строки (1 якорь + 43 черновика) вместо 17:
   - `MAXM`/`MAXP` 32/17 → 44 (потолок — shared memory `k_moe_dn_g`), `kMaxSlots` отделён (=32);
   - маски нефинитных строк 32 → 64 бита (`nf_check`, `take_nf/put_nf`, `flash_pp.cpp`, оба fault-маппинга);
   - `IDX_TAIL` 32 → 128, `kLkWords` 32 → 65, `kMaxBatchRows`/`kH4MaxRows` → 65;
   - маршрутизация MoE: цикл по `m*TOPK` вместо `e < m*TOPK` (NE=256, TOPK=8 → два прохода);
   - компакция списков строк в `k_jobs`/`k_jobs_p`: два прохода по 32 строки;
   - пределы матчинга 32 → 64 (история слота, корпус, скан);
   - бюджет строк: `lkb::cap` — доля каждого сегмента (при C=1 отдаёт все 43, при C=4 по 13);
   - буферы `b.toks` 64 → 128, тесты `lk_budget_unit` обновлены (+границы 44/65 строк).

## Открытые ограничения

- 64 строки упираются в `k_moe_dn_g`: `sacc[8][MAXM][16]` фиксированной точки = 64 КиБ при 64 строках
  (статический лимит 48 КиБ). Нужен opt-in dynamic shared memory sm_86 (99 КиБ) или переработка аккумулятора.
  Второй предел — маршрутизация `NE >= m*TOPK` (256 = 32*8); снят циклом, но число проходов растёт.
- DFlash2 в PP не реализован: гейт `flash_dfl.cuh:796` (слагаемое `p_.pp()`), батчевый шаг не вызывает
  `dfl_block` вообще, tap слоя 20 (из {20,24,28,32,36}) живёт на стадии 0. Карта и план — `docs/WIDE64.md`.
- Unit gate: 100% tests passed (30/30) on feat/w64-pp.
- One intermittent migration crash at W16/c=4 (StreamCaptureInvalidated); the repeat run passed.
- GPU-замеры: см. `docs/WIDE64.md`, раздел «Измерения» (обновляется прогоном `bench/w64/run_all.sh`).

## Следующий шаг

1. Прогнать `bench/w64/run_all.sh` (gpuq, 2 карты): армы W8/16/32/43 + паритет с lookup off, затем baseline
   трёх версий. Записать в `docs/WIDE64.md`.
2. Пересобрать `--target test` на `feat/w64-pp` и прогнать ctest (границы 44 строк).
3. Если 44 строки проходят паритет: следующий шаг к 64 — dynamic shared memory в `k_moe_dn_g`
   (`cudaFuncSetAttribute` на инстанциации `FX/WF`, запуск с размером).
4. DFlash2 PP: начать с транспорта tap-строк стадии 0 → стадии 1 в существующем канале `pp_din_/pp_dout_`
   (при split 23/17 все пять tap-слоёв на одной стадии не живут), затем вызов драфтера из батчевого шага
   на последней стадии и `dfl_catchup` по числу принятых строк.
