# SETUP-4BIT-8SLOTS — KF4, 8 слотов, равный жёсткий cap, резерв VRAM

Стенд: 2x3090 (GPU0 слои 0-22, GPU1 23-39+MTP), `FLASH_PAR=pp` (mode B), HEAD `d60c098`, ветка `feat/w64-pp`,
образ `qengine:w64-r21` (патч `FLASH_SLOT_CAP_PCT` — `src/flash/flash_capi.cpp:6111`, в git ещё не закоммичен).
Смежное: `docs/SETUP-VRAM-RESERVE.md` (резерв), `docs/README.md` §1.2 (пул vs окно модели), `docs/REVIEW-PR1.md` B1.

## 0. TL;DR

| что | значение |
|---|---|
| строк в batched-шаге, 8 слотов | `m = 8 x (kb+1) = 24` <= `CHECK(m <= 32)` — безопасно, запас 8 строк |
| 16 слотов при `--mtp-k 2` | `m = 48` -> CHECK падает: **нельзя** |
| `--max-ctx` для KF4 | **1024K = 1 048 576** (потолок модели Qwen4, выше клампится) |
| пул | 1 048 576 токенов = 2048 периодов по 512 |
| cap на слот (`FLASH_SLOT_CAP_PCT=100`) | **131 072** (= pool/8), `max_prompt_tokens` = 131 068 |
| резерв | `FLASH_EC_MARGIN_MB="3072,2560"` (держится 3.15 / 2.65 ГБ) |
| прогноз свободного после загрузки (KF4, 8 слотов, 1M) | GPU0 ~4.13 ГБ, GPU1 ~4.73 ГБ (цель 2.5 / 1.8) |

## 1. Бюджет строк: почему 8 можно, а 16 нельзя

`kb = max(0, min(k, MAXM/gmax - 1, kc1))`, `gmax = ceil(n/ngrp)`, `MAXM = 64` (`flash.h:172`), `flash_capi.cpp:8602`.
`ngrp = e->k > 0 && !e->ppb && n > MAXM/2 ? ceil(n/(MAXM/2)) : 1` (`:8592`) — это группы **последовательностей**
в одном запуске, PP тут не при чём: при `n <= 32` всегда 1, а `e->ppb` (persistent pipeline) выключает дробление.
`kc1 = (FLASH_BATCH_K1_N > 0 && n >= k1n) ? 1 : kcap`; в проде `FLASH_BATCH_K1_N=0` -> `kc1 = FLASH_BATCH_K = 64`,
`k = FLASH_MTP_K = 2` (и `--mtp-k 2`).

| n | gmax | kb | m = n(kb+1) | `CHECK(m <= 32)` |
|---|---|---|---|---|
| 8 | 8 | 2 | **24** | ok, запас 8 |
| 11 | 11 | 2 | 33 | **падает** (10 — максимум: m = 30) |
| 16 | 16 | 2 | 48 | **падает** (ровно этот случай в комментарии «reachable with 16 slots») |
| 16 c `FLASH_BATCH_K1_N=4` | 16 | 1 | 32 | ровно на пределе, запаса нет |

`CHECK(m <= 32)` — `flash.cu:8563` (ветка `grouped`, `k_moe_gu_g`: NT=4 x 8 строк = 32 строки job-списка; копия — `:8602`).
`m` считается в `Worker::batch_launch` (`flash_batch.cuh:867-880`) как сумма `rows[]` сегментов; при равных строках
`m = n x (kb + 1)`. Обе PP-стадии видят один и тот же `m`: слои делятся, строки — нет.

**Остаточный риск lookup.** `FLASH_PP_LOOKUP=1` разрешает сегменту больше строк: `lkb::cap(64, nrun, kb)` при
`nrun=8, kb=2` даёт 5 драфтов -> до 6 строк на сегмент, худший случай `8 x 6 = 48 > 32`. `brows_fit` подгоняет сумму
под `MAXM=64`, а не под 32. Жёсткая гарантия при 8 слотах: `FLASH_BLK_LMAX=3` (<=4 строки -> `m <= 32`), либо
`FLASH_PP_LOOKUP=0` (`m = 24`). Дефолт `FLASH_BLK_LMAX` в сборке QE_Q35 = 8 (`flash_seq.cu:351`).

## 2. Пул в PP: пул = --max-ctx, и он клампится 1M

`periods = ceil(max_ctx / period)`, `period = 512` (`flash.cu:3120-3121`; лог `4 sequence slots over a pool of 1680
periods` при 860 160). `FLASH_KV_AUTO` включён только при `!p_.pp()` (`:3127`), `FLASH_KV=ram` со стадиями запрещён
(`:3173`). Значит `pool_tokens = ceil(--max-ctx/512)*512`, и выше `MODEL_CTX = 1 048 576` не подняться:
`if (MODEL_CTX > NATIVE_CTX && max_t > MODEL_CTX) max_t = MODEL_CTX` (`flash_capi.cpp:4804-4806`, Qwen4).

| `--max-ctx` | пул | пул/8 |
|---|---|---|
| 840K (текущий прод) | 860 160 | 107 520 |
| 1M | **1 048 576** | **131 072** (+21.9 %) |

Патч `FLASH_SLOT_CAP_PCT=100` берёт `share = pool/nslots` и подменяет `e->ctx`, только если `share < e->ctx`
(`flash_capi.cpp:6111-6119`). При `--max-ctx 1024K`: 131 072 < 1 048 576 -> ок, каждому слоту жёстко 131 072,
всем одинаково. Это верхняя граница, не резерв («не больше доли», `REVIEW-SLOTCAP-DESIGN.md` §3): cap статический,
от стартового пула, lazy-слоты его не пересчитывают.

## 3. Резерв: FLASH_EC_MARGIN_MB, арифметика от наблюдённого

Отдельного `FLASH_VRAM_RESERVE_GB` в коде нет. Единственный кноб — `FLASH_EC_MARGIN_MB` (список по картам); он
вычитается из бюджета **экспертов** (`flash.cu:4430-4466`, `4943-4958`), пул не трогает. Держится
`margin + hostreg + graph_add` ~= margin + 240 МБ (`graph_add` = 256 - min(128, margin/2) = 128, `hostreg` = 2 МБ/ГБ
зарегистрированной host-памяти = 25 МБ при archive 12 ГБ + prefix 0.5 ГБ).

Отсчёт — измеренный старт INT6/r20 (4 слота, 840K): свободно после загрузки GPU0 1.08 GiB, GPU1 2.58 GiB, на GPU1
1.03 ГБ экспертов host-backed. Дальше только разницы:

| слагаемое | GPU0 (23 слоя) | GPU1 (17+MTP) |
|---|---|---|
| KF4: эксперты легче (`GRP_BYTES6 602 112` -> `GRP_BYTES4 405 504`; 40 файлов x 201 326 720 Б = 8.05 ГБ) | +4.63 ГБ | +3.62 ГБ |
| 8 слотов вместо 4 (156 / 103 МБ на слот, лог `per extra slot`) | -0.62 ГБ | -0.41 ГБ |
| пул 860 160 -> 1 048 576: 188 416 токенов x 5 520 Б / 6 624 Б | -1.04 ГБ | -1.25 ГБ |
| **прогноз свободного после загрузки** | **4.13 ГБ** | **4.73 ГБ** (3.70 после возврата 1.03 ГБ в VRAM) |

Байты KV на токен: `(kv_layer_bytes 1040 + 64 indexer) x QSA-слоёв` = 5 520 Б на GPU0 (слои 3,7,11,15,19) и 6 624 Б
на GPU1 (5 + MTP). Эксперты остаются все на картах: до бюджета свободно 13.71 / 11.20 ГБ против 9.58 / 7.50 ГБ
групп, а `margin_total` = 3225 / 2713 МБ меньше остатка. Поэтому `FLASH_EC_MARGIN_MB="3072,2560"` стоит 0 групп в
host и одновременно запрещает бюджету экспертов залезть в резерв. Цели `SETUP-VRAM-RESERVE.md` (GPU0 >= ~2.5 ГБ,
GPU1 >= ~1.8 ГБ) перекрыты с запасом 1.6 / 2.9 ГБ.

## 4. Диф TOML (`.../ai/broker/config/local/models/qwen4-35b-a3b-qengine.toml`)

```diff
 max_context_tokens = 817152        ->  max_context_tokens = 131072
 max_concurrency = 4                ->  max_concurrency = 8
 vram_claim_bytes = 46000000000     ->  vram_claim_bytes = 40000000000
 command = ["--max-ctx", "840K", ...] ->  command = ["--max-ctx", "1024K", "--vision", "1", "--mtp-k", "2", "--metrics-host", "0.0.0.0"]
 QE_MODEL = ".../Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212"
                              ->  QE_MODEL = "/app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207"
 FLASH_MAX_SEQS = "4"               ->  FLASH_MAX_SEQS = "8"
 FLASH_EC_MARGIN_MB = "256,2560"    ->  FLASH_EC_MARGIN_MB = "3072,2560"
 FLASH_SLOT_CAP_PCT = "100"         (уже есть, не менять);  image = "qengine:w64-r21" (уже)
```

Всё остальное дословно: `FLASH_PAR=pp`, `FLASH_PP_LAYERS=23,17`, `FLASH_MTP_K=2`, `FLASH_BATCH_K1_N=0`, `FLASH_PP_LOOKUP=1`,
`FLASH_CORPUS*`, `FLASH_KV_ARCHIVE_GB=12`, `FLASH_EC_RECLAIM_S`, `FLASH_EVICT_MIN_IDLE_S`, `FLASH_LK_SHADOW*`, `FLASH_RETURN_ORDER`,
`FLASH_EC_RECLAIM_AWAY_S`, `FLASH_PREFIX_GB`, `FLASH_VRAM_IDLE_MS`, `host_port`, `extra_ports`, `stats_url`, `image_tokens`,
`min_available_ram_gb`, `min_vram_mb_per_gpu`, `[[mounts]]`, `[requires]` (`FLASH_VRAM_LOW_MB` не задан = 128 МБ).
`max_context_tokens` = per-slot: ceiling в брокере `131072 x 8 = 1 048 576` = пул (`src/engines.py:167-173`).

## 5. Проверка (обе — bash, ничего не перезапускают без явной команды)

- `bench/w64/fit_max_ctx.sh` — эмпирика: поднимает движок на кандидате `--max-ctx`, ждёт `/health`, читает
  `nvidia-smi` и `/api/stats parallel.vram[]` (idle), идёт лестницей вниз от 1024K и печатает наибольший
  `--max-ctx`, где свободно >= цели и `host_backed_mb == 0` на обеих картах. Это и есть «мы это измерили».
  Требует остановленного прод-контейнера (pre-flight: свободно >= 20 ГБ на карту). `DRY_RUN=1` — только печать.
- `bench/w64/win_setup_check.sh` — приёмка после рестарта: `/v1/models` (`max_model_len == 131 072`,
  `max_num_seqs == 8`, `kv_pool_tokens == 1 048 576`, `max_prompt_tokens == 131 068`), `/api/stats engine.slots`
  (8 записей, caps <= пула, сумма <= пула), 8 одновременных запросов по cap/2 (все 8 живут одновременно),
  запрос выше cap -> HTTP 400 `context_length_exceeded`.

## 6. Что осталось непроверенным

1. Загрузка KF4 на момент записи не закончена (~23.8 из ~26 ГБ) — прогноз свободного подтверждать
   `fit_max_ctx.sh` на живой загрузке.
2. Риск lookup (`m = 48`, §1): либо `FLASH_BLK_LMAX=3`, либо принять (нужно >= 5 драфтов на всех 8 слотах в одном шаге).
3. Пул в PP выше 1M не растёт: 8 x 131 072 — потолок схемы; больше — только `FLASH_KV=ram` (со стадиями запрещён)
   или меньше слотов. Выигрыш KF4 (~8 ГБ) идёт в резерв, а не в контекст.