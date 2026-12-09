# Qwen4-35B-A3B на 2×3090 — единственный актуальный документ

`docs/archive/` — история, устарела (см. её README). Здесь: прод, измеренные факты, решения,
опровергнутое, открытое, как проверить, карта кода. Ветка `feat/pp-lookup-drafts`, HEAD per git log.

## 1. Прод

Брокер `ai/broker` поднимает Qwen4-35B-A3B на двух 3090: образ `qengine:2.0.0-vision-lk3`,
контейнер `gpu-broker-qengine` (порт 18090), конфиг `config/local/models/qwen4-35b-a3b-qengine.toml`.

    --max-ctx 1M --vision 1 --mtp-k 3
    QE_MODEL=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207
    FLASH_PAR=pp FLASH_PP_LAYERS=22,18 FLASH_MAX_SEQS=8 FLASH_BATCH_K1_N=0
    FLASH_MTP_K=5 FLASH_CORPUS=33554432 FLASH_KV_ARCHIVE_GB=10 FLASH_PREFIX_GB=2
    QE_CORPUS_FILE=/corpus/replies.txt        # host: ~/qe-corpus/replies.txt

Lookup в проде выключен (`FLASH_PP_LOOKUP` не задан): он убыточен, §2. Корпус при этом копится
в файл — это датасет для пересмотра решения.

| | |
|---|---|
| Карты | 2× RTX 3090 24 ГБ; GPU1 — PCIe 4.0 x16, GPU0 — 3.0 x4 (цена лишнего раунда, flash_capi.cpp:7074) |
| Хост | 62 ГБ RAM (занято ~31 ГБ) |
| Модель | Qwen4-35B-A3B INT6-DenseINT8 + MTP-голова 1207, PLE 20.8 ГБ pinned |
| Режим | pp, 2 стадии (22+18 слоёв), до 8 слотов, контекст 996147 токенов |
| Скорость | 818.8 tok/s (c4, 600 ток/стрим, lookup off) — лучшая измеренная |

## 2. Измерено

Стенд: 2×3090, INT6, pp 22,18, c4 × 600 токенов на стрим.

| Конфигурация | tok/s | AL |
|---|---|---|
| 1.7.4, дефолт | 667–727 | 1.86 |
| 2.0.0, дефолт | 747.7 | 1.86 |
| 2.0.0 + `FLASH_BATCH_K1_N=0` + `--mtp-k 3` | 794.5 | 2.72 |
| новая сборка, lookup off (база) | 818.8 | — |
| + `FLASH_CORPUS` 128 МБ/стадию | 806.7 | — |
| + `FLASH_PP_LOOKUP=1` | 577.8 (**−29 %**) | — |
| lookup + `FLASH_BATCH_LK_MIN=24` | 594.3 (−27 %) | — |

Сетка `--mtp-k` на базе: 2 → 797.3, 3 → 794.5, 4 → 763.4, 5 — **не измерена**.
Точка «`--mtp-k 5` + `FLASH_MTP_CONF=1` = 815.2» — шум: флаг в pp мёртв
(`conf_on_ = env_int("FLASH_MTP_CONF", 0) && !p_.pp()`, flash.cu:3290).

Корпус:

- `FLASH_CORPUS=33554432` токена = (N+64)·4 Б = **128 МБ VRAM на стадию** (лог: «33554432 tokens
  (128.0 MB VRAM)» на обеих стадиях);
- скан ограничен `kCorpusScan = 1<<21` = 2M новейших токенов, compile-time (flash_batch.cuh:402);
- матч короче `FLASH_CORPUS_MIN=12` не берётся;
- персистентность `QE_CORPUS_FILE` (server/app.py:3732-3770): строка = ответ, id через запятую.
  Проверено: 3 строки → рестарт → `[corpus-file] loaded 3 answers (0 bad lines)` → 6 строк; в
  проде 4 → 5 после живого запроса. Читаются последние 4096 строк, ротация на 256 МБ.

Чтение корпуса в батчевом декоде — коммит 95f2dcc. Контролируемый опыт (дословный повтор
прошлого ответа в промпте): `corpus_picks=3 offered=11 accepted=11 lookup_share=0.75`. На
синтетическом бенче корпус почти не выигрывает у истории слота (`corpus_picks=0` в окнах),
поэтому судить по синтетике нельзя — нужна агентская нагрузка.

Как корпус заработал (один абзац, четыре причины): кольцо аллоцировалось под `if (lk_avail_)`,
а в pp это false (e9e4d46); фид стоял в `check_done()` под уже выставленным `done.is_set()`
(3ecbc69); `keep_out` был `None` для обрезанного ответа, то есть для любого агентского (01dd647,
200a3bd); а стриминговый путь вообще не доходит до `check_done`, поэтому кормить надо из
накопленного `text_all` (a8cb361). Писатель файла потом получил свой флаг и fsync на ответ
(fb5687c, 6b0b897).

Сборка: dsv4 и gptoss отключены в Dockerfile (c0f4f57); их артефакты в образе ≈ 29 МБ
(10.5 + 18.1 + 0.1), пересборка по кэшу ≈ 70–90 с, полная ≈ 13 мин по шагам BuildKit.

## 3. Решения

1. **INT6 + pp**: tp отвергнут из-за prefill.
2. **Lookup — своим патчем в этой ветке, за флагами**; без `cd_`/`lkc_` путь байт-в-байт прежний
   (инвариант 95f2dcc).
3. **Lookup и персистентный декод несовместимы**: при `FLASH_PP_LOOKUP=1` persist выключается
   (flash_capi.cpp:7020), а форсировать `FLASH_PPB_PERSIST=1` движок отказывается на старте.
   Это и есть цена −29 %.
4. **В проде lookup не включаем**, пока не вернули персистентный конвейер; корпус копим файлом.
5. **Геометрия строк**: политика d=6/k=8 из арбитража в код не перенесена; задают `FLASH_BLK_HI`
   (12), `FLASH_BLK_LMAX` (8), `FLASH_BATCH_LK_MIN`, `FLASH_CORPUS_MIN`.
6. **Собираем только то, что обслуживаем** (qengine/qflash/qglm); dsv4 и gptoss не собираются.

## 4. Опровергнуто (не повторять)

| Утверждение | Что верно |
|---|---|
| «815.2 — динамика от `FLASH_MTP_CONF`» | шум: флаг в pp мёртв, разница в пределах повтора |
| «667 против 727 объясняется числом строк» | круговая подгонка, не подтверждено |
| «образ 2.5 ГБ → 812 МБ» | слои dsv4+gptoss ≈ 29 МБ; 812 МБ — CONTENT SIZE, диск 2.45 ГБ |
| «PLE у движка только int8/bf16» | неверно: INT4 по умолчанию, INT8 опцией (flash.h:474) |
| «lookup в батче только на последней стадии» | батчевый lookup включён на каждой стадии (flash_seq.cu:323); B-6 — про трафик |
| «стор 8M = 32 МБ и влезает в L2 6 МБ» | 32 > 6, противоречие; цена скана не измерена |
| «при lookup хардкод R=1» | снят (b9b2f60), R снова upstream; форсирование R=1 стоило 44 % (748→420, flash_capi.cpp:7074) |

## 5. Открыто и следующий шаг

1. **Вернуть персистентный декод вместе с lookup** (per-slot строки в `bg_task`) — это −29 %;
   без этого lookup не окупится ни на каком корпусе.
2. **Агентская нагрузка**: тот же файл/репозиторий во втором запросе — там корпус и должен дать
   выигрыш. Ожидание «4–6 пп» — оценка симулятора, **не измерено**.
3. **`--mtp-k` 5 и перепроверка 4–5** (797.3 / 794.5 / 763.4 есть) — не измерено.
4. **Цена lookup-строки и цена скана корпуса** — не измерены (нужен `ncu`).
5. **kill-switch без рестарта**, privacy (TTL, только ответы, исключения по путям) — не сделано:
   откат сейчас = потеря KV и сессий.

## 6. Собрать, запустить, померить

Сборка (текстовая, sm_86, без torch):

    docker build -t qengine:corpus-test --build-arg VISION=0 --build-arg CUDA_ARCHS=86 \
      --build-arg REVISION=$(git rev-parse HEAD) .

Перед сборкой — синтаксис сервера (однажды он уже ломался):

    python3 -c "import ast;ast.parse(open('server/app.py').read())"

Стенд (2 карты, pp, 4 стрима):

    docker run -d --name qcB --gpus all --ipc host --ulimit memlock=-1 \
      --security-opt label=disable -p 18060:8080 \
      -v ~/Projects/homelab/ai/models:/app/models:ro \
      -v ~/Projects/homelab/ai/broker/var/qengine-cache:/root/.cache/qengine \
      -e QE_MODEL=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207 \
      -e FLASH_PAR=pp -e FLASH_PP_LAYERS=22,18 -e FLASH_MAX_SEQS=4 \
      -e FLASH_BATCH_K1_N=0 -e FLASH_CORPUS=8388608 -e FLASH_PP_LOOKUP=1 \
      -e FLASH_LK_STATS=1 -e FLASH_LK_STATS_EVERY=8 \
      qengine:corpus-test --max-ctx 1M --mtp-k 3

Проверки:

- `curl -s localhost:18060/v1/models` — готовность;
- `docker logs qcB | grep lkstats` — `corpusf`, `picks`, `corpus_picks`, `lookup_share`; `corpusf`
  растёт после каждого ответа, `corpus_picks` — только на повторе текста;
- инвариант: `FLASH_PP_LOOKUP=0` даёт прежний вывод (greedy, тот же md5);
- `[corpus-file] loaded N answers (M bad lines)` при старте — файл подхватился.

## 7. Карта кода

| Файл | Что внутри |
|---|---|
| `src/flash/flash.cu` (12.3k) | Worker: аллокация кольца под `FLASH_CORPUS` (3381-3405), `ccap_/cpos_/cfill_`, `corpus_add`, `corpus_head` |
| `src/flash/flash_batch.cuh` (1.2k) | батчевый путь: `k_lk_scan_b` (375), `k_lk_scan_c_b` (403), `k_lk_pick_b` (441), `kCorpusScan` (402), запуск (803-814) |
| `src/flash/flash_capi.cpp` (8.8k) | FE и `ppb_step`: R-правило (7072), persist-переключатель (7018-7020), `lkstats` (6981) |
| `src/flash/flash_seq.cu` (915) | одиночный lookup, региональная политика, `blk_`/`blk_min_`/`blk_hi_`/`blk_lmax_` (322-336) |
| `src/flash/flash_main.cpp` (1.7k) | CLI и бенч-харнесс, `FLASH_CORPUS_FILE` (1501) |
| `src/flash/flash.h` (2.4k) | объявления Worker: `cd_`, `cn_d_`, `lkc_`, `blkccnt_` (1365) |
| `server/app.py` (5.7k) | `check_done` и фид корпуса, `QE_CORPUS_FILE` (3732-3770) |
| `ai/broker/config/local/models/qwen4-35b-a3b-qengine.toml` | прод-команда и env (§1) |
| `docs/archive/` | исходные дизайн-документы, устарели — не руководство |


## 8. Идентификация −29 % (измерено после консолидации)

Персистентный конвейер — это и есть цена lookup. Замеры на одном образе, c4 × 600 ток:

| Режим | tok/s |
|---|---|
| `FLASH_PPB_PERSIST=1` (дефолт), lookup ВЫКЛ | **818.8** |
| `FLASH_PPB_PERSIST=0`, lookup ВЫКЛ | **586.8** |
| `FLASH_PPB_PERSIST=0`, lookup ВКЛ | 577.8 |

Вывод: сам lookup стоит ~1.5 % (586.8 -> 577.8); все −29 % даёт выключение персистентного декода
(`flash_capi.cpp:7020`). Поскольку lookup форсирует не-персистентный путь, он платит 29 % чужих
денег. Порог матча `FLASH_BATCH_LK_MIN=24` (594.3) это подтверждает: платим не за проверки и не за
хиты, а за пересборку конвейера на каждом шаге.

Отсюда приоритет: связать per-slot строки в `bg_task` (см. §5 п.1) — и только потом судить о lookup.
## 9. Lookup в персистентном конвейере — работает, стоит ~0 (проверено ревью)

Патч (в коммите 891d38e, файлы flash_capi.cpp / flash_pp.cpp / flash_pp.h): `persist` больше не гасится
флагом lookup; per-slot строки считаются в bg_run/ppb_step и уходят в BgReq::rows, на входе стадии 0
клампятся по lim и бюджету MAXM группы (g.currows), batch_launch получает их на КАЖДОЙ стадии; длина
матча (batch_lk) едет в BgTake::blks, ppb_apply держит q.blk в ногу; маска non-finite считается по
реальным началам строк (ragged rows).

Измерено независимо (c4, 600 ток/стрим, INT6, pp 22,18, K1_N=0, --mtp-k 3, карты свободны):

| Режим | tok/s |
|---|---|
| persist вкл, lookup ВЫКЛ | 793.6 (мой замер) / 792.3 (агент) |
| persist вкл, lookup ВКЛ | **799.5** (мой) / 777.9 (агент) |
| persist выкл, lookup ВКЛ | 580.7 |

Lookup внутри конвейера стоит 0…+0.7 % (в пределах повтора), а не −29 %. Прошлые 577.8 были ценой
выключенного конвейера, не lookup.

Гейты ревью: два одинаковых greedy-запроса дают одинаковый md5 (DETERMINISTIC) — рассинхрона стадий
нет; picks>0, падений и CHECK нет.

**Машина отдаёт разное:** 818.8 сегодня не воспроизводится ни на старой сборке (793.9), ни на новой.
Честная база — 793–800; 818.8 в §2 — состояние машины в тот момент, а не свойство сборки.

**--mtp-k 5 не работает:** движок падает SIGSEGV при старте (2/2 прогона), стек
qe_create -> flash::pin_host -> on_fatal, адрес nil. Это дефект, а не «не измерено». Сетка:
2 → 797.3, 3 → 794.5, 4 → 763.4, 5 → падение при создании движка. Оптимум остаётся на 3.