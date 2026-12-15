# 8 агентов на паре 3090: KF4 + жёсткие равные окна (готово к окну экспериментов)

Дата: 2026-12-14, HEAD `4346c6d` (ветка `feat/w64-pp`). Это точка входа: остальные новые документы — детали.

> **АКТУАЛЬНО НА 2026-12-15 (снимок таблиц ниже — 14 дек, до FLASH_KV_POOL_TOKENS).**
> Шесть мест: `FLASH_KV_POOL_TOKENS=1290240` (2520 периодов × 512) → окно на агента **215 040** (420 периодов,
> ровно пул/6), `max_prompt_tokens 215036`. Сплит стадий **`FLASH_PP_LAYERS="24,16"`** (было 23,17): GPU0
> получил 6 KV-слоёв из 11 и +1 слой весов. Образ `qengine:w64-r22` (в нём `FLASH_KV_POOL_TOKENS` и
> округление slot cap до периода); `FLASH_EC_MARGIN_MB="256,2560"` — резерв только на мониторной GPU1
> (монитор на GPU1 после переноса HDMI 13 дек, GPU0 — x4 без монитора); после загрузки GPU0 0.91 GiB /
> GPU1 3.95 GiB свободно, 0 host-backed, все группы экспертов в VRAM (24576/24576 GPU0, 16384/16384 GPU1).
> `max_context_tokens=215040`, `agent_default_context_tokens=215040`, DSH `contextWindow: 215040`,
> компакция `thresholdRatio: 0.8` → порог 172 032. Подробности: docs/README.md §1.2–1.3.
> Проверка: `CAP=215040 POOL=1290240 bash bench/w64/win_setup_check.sh` → PASS (wall 6.4 s, 6×200 OK, 400 на 322560-токен промпт, peak live slots 4).

## 1. Что строим

Восемь агентов на одной паре карт, у каждого **жёстко гарантированное окно** контекста (не динамика):
пул делится поровну, `FLASH_SLOT_CAP_PCT=100`, запрос выше окна получает `400 context_length_exceeded`.
Веса — **4-битный чекпойнт KF4** (быстрее на 6-7 %, на 14 % меньше), под них всё пересчитано.
Часть VRAM держится **резервом** под Blender/Unity/десктоп, чтобы движок никого не выселял.

## 2. Числа

| что | значение | откуда |
|---|---|---|
| пул в PP-режиме | = `--max-ctx`, `period=512`, `periods=ceil(ctx/512)` | `flash.cu:3120-3121`; `FLASH_KV_AUTO` в PP выключен (`:3127`), `FLASH_KV=ram` со стадиями запрещён (`:3173`) |
| `--max-ctx` | **1024K = 1 048 576** (потолок `MODEL_CTX`) | `flash.h:314`, `flash_capi.cpp:4804-4806` |
| пул | **1 048 576** токенов | 2048 периодов x 512 |
| слотов | **8** (`FLASH_MAX_SEQS=8`) | — |
| окно на агента | **131 072** токена | `FLASH_SLOT_CAP_PCT=100` -> pool/8; брокер отдаёт столько же (`kv_pool_reserve_fraction=0`, `agent_default_context_tokens=131072`) |
| `max_prompt_tokens` | 131 068 | `cap - mtp_k - 2` (`server/app.py:5418`) |
| строк за шаг | **m = 24** на запуск (группа из 4 сегментов x 3 строки; `FLASH_PPB_EVROWS` расширяет план — см. §11.1) | `flash_capi.cpp:8592-8602`; CHECK `m<=32` (там же 8563) |
| потолок схемы | 8 x 131 072 — максимум в PP; больше не даст ни KF4, ни резерв | пул = контекст |

Сравнение вариантов по окну на агента: 4 слота — 262 144; **8 слотов — 131 072**; 12 — 87 381; 16 — 65 536.

## 3. Резерв VRAM (замеренный, не выдуманный)

Кноб — **`FLASH_EC_MARGIN_MB`** (МБ, список по картам). Отдельного `FLASH_VRAM_RESERVE_GB` в коде **нет**
(есть proposal-патч на 10 строк). В PP резерв не режет пул: он вычитается из бюджета экспертов
(`flash.cu:4430-4466`, `4943-4958`), т.е. «лишняя» VRAM остаётся свободной — её и видит Blender.
Правило: `свободно в покое >= пик чужого + 0.3 ГБ`; `margin += (цель - свободно_в_покое)`.

Замеры (`docs/MASTER.md` §17, пересчёт `~/qe-bench/memexp/*/res.json`):

| чужое | GPU0 margin 1536 | GPU1 margin 1280 | GPU1 margin 2560 |
|---|---|---|---|
| 0 | 2321 МБ / 0 / 109-120 tok/s | 1180 / 0 / 127 | 2314 / 0 / 133 |
| 1.8 ГБ | 493 / 0 / 111-113 | 266 / 916 вытеснено / 91 | 490 / 0 / 138 |
| 3.4 ГБ | 239 / 1348 / **20** | 276 / 2532 / 69 | 174 / 1288 / 81 |

Порог вытеснения: `чужое > свободно - 200 МБ` (`flash.cu:4386`); цена — до 5.5x на x4.
Старт новой конфигурации: **`FLASH_EC_MARGIN_MB="3072,2560"`** (цель 3.0-3.5 / 2.5-3.0 ГБ свободно).
**Измерено 2026-12-14 16:42 на KF4+1M/8 слотов:** `GPU0: 20.57 GB weights+state, 3.65 GiB free`, `GPU1: 20.20 GB, 3.52 GiB free`, все 10496 routed-групп в VRAM (0 host-backed), `nvidia-smi` 3.69/3.55 ГБ свободно. Цели 2.5/1.8 перекрыты.

## 4. Что уже лежит на диске

| артефакт | путь/имя | состояние |
|---|---|---|
| KF4-чекпойнт | `models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207` | **скачан**, 45 ГиБ, 84 шарда, индекс полный |
| runtime-образ | `qengine:w64-r21` | собран из HEAD+слот-кап, 10.2 ГБ |
| тест-образ ширины | `qengine:w64-w128` | NT=8 для ретеста 45 строк |
| конфиг прод-модели | `.../models/qwen4-35b-a3b-qengine.toml` | сейчас r21, INT6, 4 слота, cap 100 (живьём: `max_model_len 215040`) |
| готовый конфиг | `.../models/qwen4-35b-a3b-kf4-8slot.toml.ready` | KF4, 8 слотов, cap, margin, 1024K |
| переключатель | `bin/switch-kf4-8slot.sh` | `--rollback` тоже есть |

## 5. Как включить (одна команда)

```bash
bin/switch-kf4-8slot.sh          # бэкап конфига -> KF4+8+cap -> reload -> unload -> warm -> /v1/models
bin/switch-kf4-8slot.sh --rollback   # вернуть предыдущий конфиг
```

Ожидаемый `/v1/models`: `max_model_len 131072`, `max_num_seqs 8`, `kv_pool_tokens 1048576`,
`max_prompt_tokens 131068`. В логе: `[qflash] slot cap: context 1048576 -> 131072 tokens (100% of the equal share: 1048576 over 8 slots)`.

## 6. Проверка (обязательно, до замеров)

```bash
bash bench/w64/win_setup_check.sh      # /v1/models, 8 слотов в /api/stats, 8 параллельных запросов, 400 на cap+8
DRY_RUN=0 bash bench/w64/fit_max_ctx.sh  # лестница --max-ctx, читает nvidia-smi, PASS = свободно >= цели и host_backed == 0
python3 bench/w64/win_metrics.py --summary --log docker:gpu-broker-qengine   # один снимок метрик
```

## 7. Метрики окна

`bench/w64/win_metrics.py` — сбор в JSONL и отчёт: `tps` mean/p50/p95, `tokens/step` (=AL), per-slot `fill %`,
ctx used/pool, active/queued, churn в минуту (evict/pause/move/grow), power/util, RAM/experts/archive, `verdict` с флагами.
Пороги «плохого setup» — в `docs/WIN-METRICS.md`: fill >= 90 %, sum(cap) > pool, experts host-backed > 0.05 ГБ,
preemptions > 0, AL < 2.0, step_ms > 250, queue >= 2.

## 8. Тоглы для экспериментов (всё через env, без пересборки)

| ось | как | ожидание |
|---|---|---|
| число слотов | `FLASH_MAX_SEQS=4..8`, `FLASH_SLOT_CAP_PCT=100` | окно = пул/слоты; m = 3 x слоты <= 32 -> до 10 слотов |
| окно | `--max-ctx` (пул = ctx) | 1M потолок модели |
| жёсткость | `FLASH_SLOT_CAP_PCT=0` (динамика) vs `100` | сравнение «жёстко/динамически» |
| резерв | `FLASH_EC_MARGIN_MB="3072,2560"` | свободно 3.0/2.5 ГБ, 0 вытеснений |
| чекпойнт | `QE_MODEL=...KF4...` / `...INT6...` | KF4 +6.4-7.4 % tok/s, AL не мерили |
| ширина | `FLASH_BLK_LMAX` | 8 (дефолт) / 31 — на 4 слотах 31 был хуже |
| lookup | `FLASH_PP_LOOKUP=1/0` | +10.4 % задач/ч на агентской нагрузке |

## 9. Компакция (сторона клиента, движок её не делает)

Движок только отказывает: `400 context_length_exceeded` (`prompt is too long`). Компакция — в DSH-профиле:
`~/.dsh/profiles/desktop/cordis.patch.yml` (бэкап `...bak-8slots-20261214`), **уже применён**:

* запись модели `local-broker/local`: `contextWindow 430000 -> 131072` (иначе порог считался от пула и компакция не успевала);
* группа `compaction` пресета `ptc`: `thresholdRatio 0.7` (порог 91 750), `headroomTokens 16384`, `maxTokens 8192`,
  `retainTokens 32768`, `compactionRetries 2`, `maxOverflowRetries 2` — правило `ratio <= 1 - (O+B)/W` (здесь 0.75).

Нужен **рестарт DSH** и **новый чат** (сессия держит старую ревизию пресета). Подробности и чек-лист — `docs/SETUP-COMPACTION.md`.
Аналог у Claude Code: `CLAUDE_CODE_AUTO_COMPACT_WINDOW ~ 91750` (но там минимум 100 000 — на 128K-слоте это оставляет саммари ~28K).

## 10. Откат

`bin/switch-kf4-8slot.sh --rollback` + `docker` ничего не трогает: образ остаётся, чекпойнт остаётся.
Точки откатов: `.toml.bak-20261214b` (r20+INT6+4 слота), `.bak-<timestamp>` от скрипта (текущий r21+cap).
DSH: `cp cordis.patch.yml.bak-8slots-20261214 cordis.patch.yml` + рестарт.


## 11.1 Защита от переполнения строк (важно)

`FLASH_PPB_EVROWS=1` (дефолт) считает строки по группе запуска: `alloc_rows(maxm=MAXM, ceiling=row_ceiling(64, n, kb))`.
При группе из 4 сегментов и ширине `FLASH_BLK_LMAX=8` план мог дойти до 4 x 9 = 36 строк, а grouped-MoE ядро
(`k_moe_gu_g`) покрывает 32 -> `CHECK(m<=32)` = **выход процесса**. Поэтому в проде стоит **`FLASH_PPB_EVCEIL=6`**
(<= 4 x 7 = 28 строк) — гейт на уровне env, без пересборки. Правильная правка в коде: бюджет `min(MAXM,32)`
в `alloc_rows`/`brows_fit`/`lkb::cap` (backlog).

`FLASH_EVICT_MIN_IDLE_S` снижен 900 -> **120**: при 8 жёстких местах 8 разговоров держат все места
15 минут, и девятый запрос получает `engine_busy_protected`. 120 с — компромисс (архив восстанавливает KV за ~0.1 с/128K).
Отсюда же: `bench/w64/win_setup_check.sh` гонять сразу после свежей загрузки модели (скрипт сам ждёт свободное место).

## 11. Открытые риски (честно)

1. **m при lookup**: `lkb::cap` может дать до 6 строк на сегмент -> `m = 48` и CHECK `m<=32` упадёт. На 8 слотах
   с `FLASH_BLK_LMAX=8` риск низкий, но жёсткий гейт — `FLASH_BLK_LMAX=3` (считает `fit_max_ctx.sh`/`win_setup_check.sh`).
2. **Резерв — прогноз**: числа 4.1/4.7 ГБ получены вычитанием дельты весов, не замером. Меряется `fit_max_ctx.sh`.
3. **AL у KF4 не мерили** (в прошлой кампании logprobs/accept не снимались): `bench/w64/kf4_accept.sh` закрывает это
   до переключения прода, если окно позволит; иначе KF4 идёт в прод с оговоркой.
4. **KF4-качество**: 81.2 % -> 82.1 % solved на 80 задачах (n=3), goodput +0.7 % — статистически «не хуже», не «лучше».
