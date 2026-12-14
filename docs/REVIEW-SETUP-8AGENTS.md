# REVIEW-SETUP-8AGENTS — SETUP-4BIT-8SLOTS.md, win_setup_check.sh, fit_max_ctx.sh

HEAD `70abd1a` (задача выдана на `4346c6d`; на 70abd1a добавлен runbook/конфиг/скрипты, код движка тот же). Метод: чтение
кода на HEAD, живой лог контейнера `gpu-broker-qengine` (образ `qengine:w64-r21`, argv `--max-ctx 1024K --mtp-k 2`,
`FLASH_MAX_SEQS=8`, `FLASH_EC_MARGIN_MB=3072,2560`, `FLASH_SLOT_CAP_PCT=100`, `FLASH_PP_LOOKUP=1`), `/v1/models` и
`/api/stats` работающего движка, `config.json` чекпойнта KF4, расчёт `lkb::cap`/`row_ceiling`/`alloc_rows` по коду.
Ничего не запускалось; docker, GPU и прод-конфиг не трогались. `bench/w64/win_setup_check.sh` в это время правил
параллельный агент (mtime 16:51), поэтому в §D отмечено, что уже исправлено им, а что осталось.

## Таблица

| claim | verdict | evidence | consequence |
|---|---|---|---|
| `/v1/models`: 131072 / 8 / 1048576 / 131068 | **verified** | живой ответ: `max_model_len 131072, max_num_seqs 8, kv_pool_tokens 1048576, max_prompt_tokens 131068`; `limits()` `server/app.py:5413-5421`, `max_prompt_tokens = max(slots)-mtp_k-2` | приёмка может сверять эти 4 поля как есть |
| `m = 8 x (kb+1) = 24 <= CHECK(m <= 32)`, «запас 8 строк» | **частично** | 24 — план **вызова** (`brows`, nrun=8); запуск в PP несёт одну группу декода: `FLASH_PPB_GROUPS` default = N = 2 -> 4 слота (`flash_pp.cpp:1023`, ребаланс `:1046`), обычный запуск = 12-24 строки; `CHECK(m <= 32)` — `flash.cu:8563` (WF 5 = KF4) и `:8602` | план вызова 24 <= 32 верно; «запас 8» не про запуск, а безопасность зависит от lookup (ниже) |
| `ngrp = 1` при n=8 в PP, `gmax = 8`, `kb = 2` | **verified** | `ngrp = e->k>0 && !e->ppb && n>32 ? ... : 1` (`flash_capi.cpp:8602`): 8 <= 32 и `e->ppb` непуст -> 1; `gmax=8` (`:8603`); `kb = max(0, min(e->k=2, 64/8-1, kc1=64))` (`:8612`, `k1n=0` -> `kc1=kcap=64`, `:8601,8611`) | `bnseg_` (`flash_batch.cuh:924`) в бюджете строк не участвует, на kb не влияет |
| `lkb::cap(64, nrun, 2)` = 5 драфтов при n=8, «худший случай 8x6 = 48» | **refuted** как риск | cap по `src/lk_budget.h:72-78`: 63, 30, 19, 13, 10, 8, 6, **5** для nrun = 1..8; но запуск = одна группа, а группа из 4 возможна только при nrun >= 7, где cap = 6 -> 7 строк -> **28**, при nrun=8 -> 24 | 48 недостижимо: план вызова ограничен долей пула, а не 8 сегментами в запуске |
| «16 слотов при k=2 -> m = 48 -> CHECK падает: нельзя» | **refuted** для этого стенда | n=16 -> `cap(64,16,2) = 2 = kb` -> все шаги plain (3 строки), 2 группы по 8 -> 24; верно только для TP, где запуск один | аргумент «8 можно, 16 нельзя» перевёрнут; слоты ограничивает state (156/103 МБ на слот, лог) и пул, а не 32 строки |
| `FLASH_PPB_EVROWS` (default 1) безопасен при 8 слотах | **refuted — главный риск** | `flash_pp.cpp:1191-1226` пересчитывает строки по группе через `alloc_rows(mt, ..., maxm = MAXM = 64, ceiling = row_ceiling(64,4,2) = 26)`; `mt = min(b.blks.back(), rem-1, 15)`, а `blks.back() = L <= FLASH_BLK_LMAX = 8` (`flash_batch.cuh:469-470,1251`) -> до 9 строк на сегмент. Расчёт: 3 длинных = 30 (ок), **4 длинных = 36 > 32 -> CHECK** | при 7-8 активных слотах и всех 4 слотах группы на ширине 8 движок выходит (`qe_fatal_check`), а не теряет строки |
| `FLASH_BLK_LMAX=3` гарантирует m <= 32 при lookup | **verified** | `L = min(lng ? lmax : k, ...)` и `em[MAXM+1] = L` -> `blk_got_ <= lmax` (`flash_batch.cuh:469-470`, `:1251`); при lmax=3: `mt <= 3` -> 4 строки на сегмент -> **16** (и в `alloc_rows`, и в плане вызова) | совет §1 документа верен, но по другой причине: он режет `mt` в EVROWS, а не «долю вызова» |
| `FLASH_PPB_EVROWS=0` как замена LMAX | **verified с оговоркой** | без EVROWS строки = план `brows` = `1 + min(cap(64,nrun,2), 8)`: nrun=8 -> 6 -> 24, nrun=7 -> 7 -> 28, nrun=6 -> 9 -> 27, nrun=4 -> 9 -> 18 | при <= 8 слотах достаточно и одного `EVROWS=0`; при `FLASH_PPB_GROUPS=1` или > 8 слотах — нет (8 x 9 = 72 -> 64) |
| CHECK(m <= 32) «деградирует» строки | **refuted** | `CHECK` -> `qe_fatal_check()` -> `fatal_exit` (`src/kernels/watchdog.cu:278-285`) | m > 32 = выход процесса движка, а не потеря строки |
| `--max-ctx 1024K` -> пул 1048576, и это разрешено | **verified** | `periods = ceil(max_ctx/period)` (`flash.cu:3120`), period = 512 (PP: 1 ранг на стадию, `make_stage_plans` -> `make_plan(1)` = 512x1); лог: `8 sequence slots over a pool of 2048 periods`; `MODEL_CTX = 1048576` (`flash.h:314`) = `text_config.max_position_embeddings` (config.json), кламп только выше (`flash_capi.cpp:4804-4806`), `ctx_arg` K = 1024 (`server/app.py:6123-6127`) | 1024K — потолок, он достигнут; выше не поднять (`FLASH_KV=ram` со стадиями запрещён, `:3173`) |
| `FLASH_SLOT_CAP_PCT=100`, 8 слотов -> ровно 131072, `max_prompt_tokens` 131068 | **verified** | `share = pool/nsl*min(100,scp)/100` (`:6114`), блок `:6111-6119`; лог: `slot cap: context 1048576 -> 131072 tokens (100% of the equal share: 1048576 over 8 slots)`; живой `/v1/models` 131072/131068 | 8 x 131072 = 1048576 = пул ровно, без запаса (overcommit нет, люфта тоже) |
| cap статический, от стартового пула, lazy-слоты его не пересчитывают | **verified** | единственное чтение `FLASH_SLOT_CAP_PCT` — `:6111`, один раз на create от `e->np*e->period` | cap не растёт при возврате KV/сжатии пула |
| Резерв: прогноз GPU0 4.13 ГБ, GPU1 4.73 / 3.70 ГБ | **refuted** | измерено с этим конфигом: `GPU0 3.65 GiB free`, `GPU1 3.52 GiB free` (лог), stats `free_mb` 3727/3584, `host_backed_mb 0.0`; пересчёт из таблицы самого документа: 1.08+4.63-0.62-1.04 = **4.05**; 1.55+3.42-0.41-1.25 = **3.31** | ошибка метода ±0.4 ГиБ; в §3 перепутан знак у 1.03 ГБ host-backed и дельта экспертов GPU1 (+3.42, не +3.62: 17408 групп x 196608 Б) |
| margin `3072,2560` держит 2.5 / 1.8 ГБ (цель 2.5-3.0) | **verified** | 3.65 / 3.52 ГиБ свободно при 8 слотах и 1M; бюджет экспертов: GPU0 `12.70 GiB free -> 23552 of 23552`, GPU1 `10.23 -> 17408 of 17408`, 0 host-backed; `margin_total = 3072+25+128 = 3225 / 2713 МБ` (`flash.cu:4430-4466`) | запас 1.1 / 1.7 ГиБ сверх цели; резерв менять не нужно |
| «каждые +160K токенов = ~0.8 ГБ на карту» | **частично** | 5520 Б/токен GPU0 -> 0.88 ГБ, 6624 Б GPU1 -> 1.06 ГБ (сходится с логом: префикс 11893 ток = 0.14 ГБ KV на две карты) | для GPU1 0.8 занижает на 30 % |
| win_setup_check: запрос выше cap -> 400 `context_length_exceeded` | **refuted**, исправлено | `filler()` строит 4 символа/токен, измерено 4.84 (лог: запрос 65536 -> 54129 токенов) -> `over = CAP + 8` = ~108K токенов < 131068 -> HTTP 200 | проверка 4 не могла пройти; правка `over = int(CAP * 1.5)` (~162K) в §D |
| win_setup_check: caps/offsets на `/api/stats` | **частично**, ложный FAIL был | регион выдаётся при старте разговора (`flash_capi.cpp:479` `base/cap`, `cap 0: none`), живой stats: caps `[1536,15872,0,...]`, offs `[0,1536,0,...]`; на idle все cap/off = 0 | на штатном idle-движке скрипт падал дважды; правка в §D, проверена на синтетическом stats |
| win_setup_check: 8 слотов живут одновременно | **verified** (исправлено параллельно) | счётчик берёт `max(engine.slots[].active, jobs со state prefill/decode)`; `slot` в job заполняется только в `prefill_done` (`metrics.py:68,88`), определение движка — `state != queued` (`metrics.py:211`) | гонки нет; фаза нагрузки теперь 8 x 6144 токена (`LOAD_TOK`), т.е. проверяет допуск, а не пул |
| fit_max_ctx: поля nvidia-smi и вердикт | **verified** | `--query-gpu=memory.free --format=csv,noheader,nounits -i N` (МиБ, по карте); вердикт = free >= TARGET и hb == 0 и seqs == SLOTS и mml == pool/SLOTS, лестница вниз, `chosen.env` | логика приёмки верная; TARGET в ГиБ (2.5 -> 2560 МиБ), это на 3 % строже «2.5 ГБ» |
| fit_max_ctx: «восстанавливает конфиг» | **n/a** | прод-конфиг не пишется: свой контейнер `qe-fit` на 18160/18161, `cleanup()` в trap и после каждого boot, вывод в `$OUT/chosen.env` | восстанавливать нечего; при SIGKILL контейнер останется (trap только TERM/INT) |

## A. Бюджет строк: где на самом деле 32 (пункты 1-2)

`m` — сумма строк сегментов запуска (`flash_batch.cuh:867-878`, там `CHECK(m <= MAXM = 64)`), а 32 — предел ядра
`k_moe_gu_g` (`flash.cu:8563` для `moe_wf`-ветки KF4 и `:8602` для общей grouped-ветки). В PP запуск — это группа
декода (`FLASH_PPB_GROUPS` default N = 2), поэтому строк на запуск — это строки 2-4 сегментов группы, а не 8 слотов.

Обычный план (`brows`) безопасен: `rows = 1 + min(lkb::cap(MAXM, nrun, 2), BLK_LMAX)`, а группа из 4 сегментов
возможна только при nrun >= 7, где cap = 6: nrun=7 -> 7 строк -> 28, nrun=8 -> 6 -> 24, nrun <= 6 -> 27 и меньше.

Ломает его `FLASH_PPB_EVROWS=1` (default, `flash_pp.cpp:1191-1226`): `alloc_rows` пересчитывает строки по группе,
`maxm = MAXM = 64`, `ceiling = row_ceiling(64, 4, 2) = 26`, и `mt = min(blks.back(), rem-1, max(0, 64/ahead)-1)`.
`blks.back()` — драфты, найденные прошлым шагом, он ограничен `FLASH_BLK_LMAX` (default 8, `flash_seq.cu:351`),
поэтому `mt <= 8` -> 9 строк на сегмент независимо от доли вызова: **4 длинных сегмента = 36 > 32**. Три — 30, ок;
нужны именно все четыре слота группы на максимальной ширине (совпадение >= 12 токенов, `FLASH_BLK_HI=12`).

Что ограничивает: `FLASH_BLK_LMAX=3` (4 строки -> 16, рекомендация §1 документа — верна), `FLASH_BLK_LMAX<=6`
(7 -> 28) или `FLASH_PP_LOOKUP=0` (3 -> 12); `FLASH_PPB_EVROWS=0` тоже достаточно для <= 8 слотов (24-28), но не
при `FLASH_PPB_GROUPS=1` или > 8 слотах. Правильная правка — в коде: бюджет строк `min(MAXM, 32)` в
`alloc_rows`/`brows_fit`/`lkb::cap` для сборки с grouped MoE.

## B. Пул и cap (пункты 3-4)

Пул в PP = `ceil(--max-ctx/512)*512` (`flash.cu:3120`; `KV_AUTO` только при `!p_.pp()`, `:3127`): 1024K -> 1048576 =
2048 периодов по 512, подтверждено логом. Кламп `MODEL_CTX` = 1048576 = `max_position_embeddings` модели, т.е. 1024K
стоит ровно на потолке и не клампится (кламп только выше, `:4804-4806`). `FLASH_SLOT_CAP_PCT=100` даёт pool/8 = 131072
каждому слоту, `max_prompt_tokens` = 131068 (`app.py:5418`; `server/engine.py:260` `slots = [max_t]*n`, `max_t` =
`qe_max_context` = `e->ctx`). Сумма cap ровно равна пулу: overcommit нет, люфта тоже.

## C. Резерв: пересчёт (пункт 5)

| слагаемое | GPU0 | GPU1 | источник |
|---|---|---|---|
| якорь INT6/r20, 4 слота, 840K | 1.08 | 2.58 - 1.03 = 1.55 | SETUP-VRAM-RESERVE.md; 1.03 ГБ экспертов были в host -> VRAM свободнее, знак в §3 перепутан |
| KF4 легче (GRP_BYTES 602112 -> 405504) | +4.63 | +3.42 | 23552 / 17408 групп x 196608 Б (лог) |
| 8 слотов вместо 4 | -0.62 | -0.41 | лог: 156 / 103 МБ на доп. слот |
| пул 860160 -> 1048576 | -1.04 | -1.25 | 188416 x 5520 / 6624 Б |
| итого прогноз | 4.05 | 3.31 | |
| **измерено** (лог, host_backed = 0) | **3.65 GiB** | **3.52 GiB** | `[qflash] GPU0/GPU1: ... GiB free` |

Цифры документа (4.13 / 4.73 / 3.70) не воспроизводятся ни из его таблицы, ни из замера; сам выбор `3072,2560` при
этом верный — цели 2.5 / 1.8 ГБ перекрыты на 1.1 / 1.7 ГиБ. Пул уже 1M в этом замере, дальше он не растёт
(`MODEL_CTX`), так что догоняющего расхода VRAM не будет; +160K токенов стоит 0.88 / 1.06 ГБ, а не 0.8.

## D. Скрипты (пункт 6)

`fit_max_ctx.sh` — ошибок не нашёл: поля и вердикт верные (см. таблицу), прод-конфиг не трогает. Слабое место:
`mml != exp_cap` печатается как «cap not applied», хотя это может быть и кламп контекста движком (`e_pool` не
сверяется с кандидатом).

`win_setup_check.sh` — его правил параллельный агент (уже исправлены offs-vs-placed, salt для разных промптов,
503-retry, счётчик живых слотов). Два дефекта исправлены мной на этой версии и проверены на синтетическом
`/api/stats` (idle: 0 регионов -> ok; loaded: 2 из 2 -> ok; подмена offset -> FAIL) и на фейковом движке:

```diff
-over = CAP + 8
+# filler() даёт 4 символа/токен, а токенизатор — 4.84 (измерено: 262144 симв. = 54129 токенов): «CAP + 8» было
+# ~108K токенов, ниже cap 131068 -> HTTP 200, проверка 4 не проходила. 1.5 x CAP ~ 162K: выше cap, отказ по cap.
+over = int(CAP * 1.5)
```
```diff
-  if [ "${CAP_MAX:-0}" -le "$CAP" ] 2>/dev/null && [ "${CAP_MAX:-0}" -gt 0 ] 2>/dev/null; then
-    ok "largest region cap = $CAP_MAX <= $CAP"
-  else
-    bad "largest region cap = ${CAP_MAX:-?}, expected 0 < cap <= $CAP"
-  fi
+  # a slot holds a KV region only while a conversation claims it (flash_capi Slot::base/cap, cap 0 = none), so the
+  # idle engine this check is meant to run on has none: report that instead of failing on a zero cap.
+  if [ "${N_PLACED:-0}" = 0 ]; then
+    ok "no KV region placed yet (idle engine: regions are assigned per conversation)"
+  elif [ "${CAP_MAX:-0}" -le "$CAP" ] 2>/dev/null; then
+    ok "largest region cap = $CAP_MAX <= $CAP"
+  else
+    bad "largest region cap = ${CAP_MAX:-?} > $CAP"
+  fi
```

## E. Что делать до 8-агентного прогона

1. `FLASH_BLK_LMAX=3` (как в §1 документа; до 4 строк -> 16) — либо `FLASH_BLK_LMAX<=6` (28), либо
   `FLASH_PPB_EVROWS=0` (24-28 при <= 8 слотах), либо `FLASH_PP_LOOKUP=0` (12). Иначе `CHECK(m <= 32)` в grouped
   MoE убивает движок на полной группе из 4 широких сегментов.
2. Правка кода (вне рамок этой задачи): бюджет строк 32 в `alloc_rows`/`brows_fit`/`lkb::cap` для QE_Q35.
3. В SETUP-4BIT-8SLOTS.md переписать §1 (m = 12-24 на запуск; риск от `EVROWS`, а не от `lkb::cap`; 16 слотов не
   падают) и §3 (замеры 3.65 / 3.52 вместо прогноза 4.13 / 4.73); в §4 добавить `kv_pool_reserve_fraction = 0.0`
   (иначе брокер по умолчанию отдаёт 95 % пула, `src/engines.py:172-178`).
