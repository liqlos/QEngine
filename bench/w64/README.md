# bench/w64 — стенд Wide-64: эксплуатационное руководство

Каталог: `/data/qe-wt/mig230/bench/w64`. Всё ниже проверено по файлам каталога и по исходникам
`src/` этого дерева (ссылки вида `src/flash/flash_capi.cpp:4775` — на строку в рабочей копии).
Стенд: 2×RTX 3090, PP2, INT6-DenseINT8, модель
`/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212`, 4 слота, greedy,
`enable_thinking=false`. Все числа стенда — tok/s на поток (c=1) и суммарно (c=4).

Состав: **21 shell-скрипт + 5 python-файлов + `results/`** (считая `a2.sh`, появившийся уже в процессе
работы). Двух скриптов из плана в дереве нет (`ladder2.sh`, `change.sh`) — см. §5.3 и §12;
`k1.sh` и `a2.sh` в плане не значились, но существуют и описаны.
Запускать только через `bash <файл>`: бит `x` есть не у всех, а скрипты и сами зовут друг друга через `bash`.

---

## 1. типовой цикл

Один цикл = собрать образ → прогнать гейт → прогнать арм → свести таблицу → сравнить паритет.

```bash
cd /data/qe-wt/mig230

# 1. образ под тег задачи (VISION=0 — без torch/pillow: текстовый движок, сборка быстрее)
docker build -t qengine:<tag> \
  --build-arg VISION=0 --build-arg CUDA_ARCHS=86 --build-arg REVISION=<tag> .

# 2. гейт корректности: CPU-тесты (ctest + python CPU-тесты), GPU и модель не нужны
docker build --target test -t qengine:<tag>-test \
  --build-arg VISION=0 --build-arg CUDA_ARCHS=86 --build-arg REVISION=<tag> .

# 3. арм(ы): каждый скрипт сам поднимает контейнер, гоняет фикстуры и кладёт JSON в results/
IMG=qengine:<tag> bash bench/w64/matrix_w64.sh

# 4. сводка по всем (или перечисленным) армам
python3 bench/w64/summary.py                    # все results/*.json
python3 bench/w64/summary.py w64_off w64_w16    # только эти

# 5. паритет жадной генерации: exit 1, если тексты расходятся
python3 bench/w64/parity.py bench/w64/results/w64_off.json bench/w64/results/w64_w16.json
```

Смысл build-аргументов (проверено по `Dockerfile`):

| arg | default | что делает |
|---|---|---|
| `VISION` | `1` (`Dockerfile:143`) | `0` не ставит torch/pillow (`Dockerfile:154`); движку текста хватает |
| `CUDA_ARCHS` | `86;89;120` (`Dockerfile:20`) | для 3090 достаточно `86` |
| `REVISION` | `unknown` (`Dockerfile:22`, `:341`) | пишется в `-DQE_GIT_HASH` и в OCI-метку; тег задачи |

`--target test` (`Dockerfile:110`) собирает `tests/` в тот же CMake-каталог, гоняет `ctest` (без
`vmm_range_unit`) и затем 19 model-free python-тестов; падение любого валит сборку. Это и есть
«гейт» в смысле §9 — но сам `bench/w64/gate.sh` про другое (паритет, см. §6.5).

Контейнер всегда слушает **8080** внутри (`Dockerfile:331`, `EXPOSE 8080 9393`), наружу проброшен
`-p <port>:8080`. Все arm-скрипты (кроме `aimd.sh` :18079, `crash_repro.sh` :18072 и `tp2_*` :1809x) используют
порт **18070** — поэтому скрипты нельзя гонять параллельно: они ещё и сносят контейнер с тем же
именем `qe-w64-<arm>`.

---

## 2. Общая механика: `ab.py`

`ab.py` — единственная точка запуска арма. Он поднимает контейнер, ждёт `/v1/models`, гоняет
фикстуры через OpenAI-совместимый `/v1/chat/completions` (stream + `include_usage`), снимает
`/api/stats` до и после, выдёргивает из лога `lkstats` и пишет один JSON.

```
usage: ab.py --name lk_on --image qengine:2.3.0-mig --env FLASH_PP_LOOKUP=1 ...
             [--scenarios edit,edit2,fresh,tool] [--conc 1,4] [--reqs 2] [--max-tokens 256]
             [--temperature 0] [--port 18070] [--out DIR] [--keep] [--corpus DIR]
```

| флаг | default | смысл |
|---|---|---|
| `--name` | обязателен | имя арма; файл `results/<name>.json`, контейнер `qe-w64-<name>` |
| `--image` | `qengine:2.3.0-mig` | образ |
| `--env` | — | повторяемый `K=V`, уходит как `-e K=V` (порядок сохраняется в JSON) |
| `--mount` | — | повторяемый **только спек** `host:container[:ro]`, обёртка сама добавит `-v` |
| `--args` | `--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0` | строка аргументов сервера, ставится **после имени образа** |
| `--scenarios` | `edit,edit2,fresh,tool` | список через запятую; `repeat` в default НЕ входит |
| `--conc` | `1,4` | конкурентность, по группе на каждое значение |
| `--reqs` | `2` | запросов в группе (пул на `conc` потоков) |
| `--max-tokens` | `256` | лимит ответа (скрипты ставят 300/400) |
| `--temperature` | `0.0` | greedy |
| `--port` | `18070` | хост-порт (`-p port:8080`) |
| `--gpus` | `0,1` | `--gpus '"device=0,1"'` — обе карты |
| `--corpus` | `/tmp/qe-w64-corpus` | хост-каталог, монтируется в `/corpus` (создаётся) |
| `--out` | `<bench/w64>/results` | куда писать JSON |
| `--keep` | выкл | не сносить контейнер после прогона (для `docker logs`) |
| `--warm` | `1` | «прогревочных» запросов на сценарий, 64 токена, не измеряются |
| `--logprobs` | `0` | `top_logprobs=N` на позицию; складывается в `lps` каждого запроса |

### 2.1 docker lifecycle (по коду `main()`)

1. `mkdir -p out corpus`; имя `qe-w64-<name>`; URL `http://127.0.0.1:<port>`.
2. `docker rm -f qe-w64-<name>` — сносит хвост прошлого прогона (важно: имя общее на все скрипты).
3. `docker run -d --name ... --gpus '"device=0,1"' --ipc host --ulimit memlock=-1
   --security-opt label=disable -p <port>:8080 -v <models>:/app/models:ro
   -v <cache>:/root/.cache/qengine -v <corpus>:/corpus [-v <--mount>...]
   -e QE_MODEL=<MODEL_DIR> [-e ...] <image> <--args>`.
4. `wait_ready`: до 300 с, каждые 5 с — `docker inspect -f {{.State.Running}}`; если контейнер
   умер — `ready=false`, в `why` хвост `docker logs --tail 20`; иначе `GET /v1/models` == 200.
5. Если не поднялся: JSON всё равно пишется (`ready:false`, `groups:[]`), контейнер сносится,
   код возврата 1. Это единственный случай, когда арм оставляет JSON без групп.
6. Прогрев: по `--warm` запросов на каждый сценарий, 64 токена, **не** попадают в результаты.
7. Догрев корпуса: `fixtures.warm(sc)` — для `edit2` это один полный запрос `edit` (кладёт ответ
   в кольцо корпуса), для остальных пусто; повторяется `max(1, reqs)` раз.
8. Измерение: для каждого сценария и каждой `conc` — `run_group` (пул потоков, `reqs` запросов).
9. `stats0` до, `stats1` после; `lkstats` = последние 6 строк `[lkstats]`; `log_tail` 40 строк,
   `log_head` 40 строк; JSON; если не `--keep` — `docker rm -f`.

Важно: `docker rm -f` — это SIGKILL, поэтому `atexit`-хук сервера (запись корпуса в файл) не
выполняется; см. §2.3.

### 2.2 монтирования

| host | container | режим | зачем |
|---|---|---|---|
| `~/Projects/homelab/ai/models` | `/app/models` | `ro` | веса; `QE_MODEL` указывает на подкаталог |
| `~/Projects/homelab/ai/broker/var/qengine-cache` | `/root/.cache/qengine` | rw | кэш движка между прогонами |
| `--corpus` (default `/tmp/qe-w64-corpus`) | `/corpus` | rw | каталог корпуса (пустой на старте арма) |
| `--mount /data/dflash2:/dflash2:ro` | `/dflash2` | `ro` | вес DFlash2 (753 МБ) |

Пути в `ab.py` зашиты: `MODELS`, `CACHE`, `MODEL_DIR` (константы в начале файла) — при переносе
стенда править их, а не скрипты.

### 2.3 каталог корпуса и `QE_CORPUS_FILE`

`ab.py` создаёт каталог и монтирует его, но **сам env не ставит**: `QE_CORPUS_FILE=/corpus/replies.txt`
пишут скрипты. Этот файл читает python-сервер (`server/app.py:493,540,562`), а не движок:

* формат — одна строка = один ответ, id токенов через запятую (`server/corpus_store.py`);
* на старте грузится «новее» из `replies.txt`/`.bak` + `replies.txt.cur` в пределах
  `0.7 * FLASH_CORPUS` токенов (`app.py:541`), каждая строка уходит в `engine.add_corpus`;
* каждый ответ дописывается в `replies.txt.cur`; ротация в `replies.txt` — только на чистом
  завершении (`atexit`), а фоновый писатель сбрасывает буфер раз в `QE_CORPUS_FLUSH_S` (default
  **900 с**, `app.py:511`).

Практический вывод: арм живёт ~1–1.5 мин, каталог пустой, `docker rm -f` — значит файл за прогон
не появляется и ничего не загружает. Кольцо корпуса наполняется **в памяти** из ответов этого же
процесса (`_corpus_add` → `gen.engine.add_corpus`), поэтому важен `--warm`, а не файл. `QE_CORPUS_FILE`
в армах нужен, чтобы путь персистентности был таким же, как в проде, и чтобы его случайно не
сломать; на числа он не влияет.

### 2.4 прогрев и «второй запрос»

`--warm 1` (default) делает по одному 64-токенному запросу на сценарий; `fixtures.warm()` добавляет
полноценный `edit` перед `edit2`. Без этого `edit2` меряет холодную историю, а lookup-арм показывает
не то, ради чего он сделан: в `matrix_w64.sh`/`aimd.sh` warm-режим — это `--reqs 2` плюс `--warm 1`,
в `ladder2.sh` наоборот `--reqs 1 --warm 0` (холодная лестница).

### 2.5 `--logprobs` и `--keep`

`--logprobs N` включает `logprobs`/`top_logprobs` и складывает в `lps` каждого запроса список
`{t, l, top:[(token, logprob), ...]}` — это вход `lp_cmp.py`. Без флага `lps` пустой.
`--keep` оставляет контейнер `qe-w64-<name>` живым после записи JSON: скрипты (`aimd.sh`, `dfl_*`, `cmp.sh`,
`kdfix.sh`, `k1.sh`, `dbg_pp.sh`, `profile.sh`) читают из него `docker logs` и только потом делают
`docker rm -f` сами.

### 2.6 что пишется в `results/<name>.json`

```
name image env[] args gpus ready why stamp model
groups[]            # по группе на (scenario, concurrency)
  scenario concurrency wall_s out_tokens agg_tok_s per_stream_tok_s ttft_p50_s
  requests[]        # ttft_s gen_s out_tokens prompt_tokens tok_s e2e_s sample text lps
stats0 stats1       # /api/stats: session rate runs parallel global graphs sched host_memory
lkstats[]           # до 6 последних строк [lkstats]
log_tail[] log_head[]
```

`tok_s` = `(completion_tokens - 1) / gen_s`, где `gen_s` — от первого контентного дельта до `usage`;
`agg_tok_s` = сумма `out_tokens` / `wall_s` группы; `per_stream_tok_s` = медиана `tok_s`;
`ttft_p50_s` = медиана TTFT. Запросы с ошибкой в `tok_s` не учитываются (но остаются в `requests`).

---

## 3. `fixtures.py` — сценарии

Библиотека без CLI, без файлов и сети. Промпты детерминированы.

| сценарий | что это | prompt_tokens (замер) | зачем |
|---|---|---|---|
| `edit` | файл на 22 блока, «переименуй `step_1_5` в `clean_rows` целиком» | 2179 | ответ копирует prompt → lookup принимает длинные цепочки |
| `edit2` | вторая правка того же файла (`step_1_9` → `coerce_rows`) | 2163 | работает корпус после `edit` |
| `repeat` | «воспроизведи блок дословно» (18 блоков) | 1762 (старая формулировка 1751) | максимально копирующая нагрузка |
| `fresh` | новый код: LRU-кэш с лок-ами, статистикой, итератором | 69 | свободный текст, lookup не помогает |
| `tool` | JSON tool-call на 4 инструмента | 132 | структурный ответ |

`code_file(seed, blocks)` даёт повторяющуюся **форму**, но разный текст; `spec_module()` = `code_file(1, 22)`
фиксирован, чтобы все армы видели одинаковый prompt. `block()` = `code_file(7, 18)` для `repeat`.
`prompt(name)` бросает `SystemExit` на неизвестное имя. `warm(name)` — см. §2.4.

Замечание по истории: `repeat` в старом виде заставлял модель отвечать «user message is empty»
(19 токенов). В `results/` это видно как `out_tokens=19` у `w64_*`/`w64_smoke`; текущая фикстура даёт
300–400 токенов (`w64c_*`, `l2_*`, `aimd_*`). Колонку `repeat` у `w64_*` в сравнениях не использовать.

Проверить prompt можно так: `cd bench/w64 && python3 -c "import fixtures; print(len(fixtures.prompt('edit')))"`.

---

## 4. Справочник env (defaults — из `src/`, не из скриптов)

Механика чтения: `src/env.h` — пустая строка = «не задано, default», нечисло → default + warning.
Все lookup-армы в PP обязаны ставить `FLASH_PP_LOOKUP=1`: без него `flash_capi.cpp:5411`
принудительно включает `g_lookup_off` и печатает `[qflash] FLASH_PAR=pp: lookup drafts off`.

### 4.1 ширина / lookup / корпус

| переменная | default | где | смысл |
|---|---|---|---|
| `FLASH_PP_LOOKUP` | `0` | `flash_seq.cu:338`, `flash_capi.cpp:5411,7904` | батчевые lookup-черновики на PP-стадиях; `0` = черновиков нет |
| `FLASH_LOOKUP` | `1`, на PP принудительно 0 | `flash.cu:3644` | device-lookup (TP-путь) |
| `FLASH_BATCH_LOOKUP` | `1` | `flash_seq.cu:338` | lookup-черновики в батчевом шаге |
| `FLASH_CORPUS` | `0` (off), в токенах | `flash.cu:3747,3765` | кольцо ответов; VRAM = 4 Б/токен, `33554432` = 128 MiB; аллоцируется даже при lookup off |
| `FLASH_CORPUS_MIN` | `12` | `flash_batch.cuh:817`, `flash.cu:12478` | минимальный матч; скрипты ставят `8` |
| `FLASH_CORPUS_SCAN` | `1<<21` = 2097152 | `flash.cu:3771`, `flash.h:1664` | сколько новейших токенов кольца сканировать; `0` = всё кольцо |
| `QE_CORPUS_FILE` | не задан (off) | `server/app.py:493,540,562` | персистентность ответов (python), см. §2.3 |
| `FLASH_BLK_HI` | `12` на QE_Q35, иначе `0` | `flash_seq.cu:345,350` | порог длины матча, с которого сегмент получает «длинные» lookup-строки; `0` = выключено |
| `FLASH_BLK_LMAX` | `8` на QE_Q35 (иначе `16`), clamp `0..MAXP-1` = `0..63` | `flash_seq.cu:348,351` | максимум lookup-черновиков на сегмент |
| `FLASH_BLK_L0` | `0` | `flash_capi.cpp:8247` | ramp: первый длинный шаг проверяет `L0`, каждый полностью принятый удваивает |
| `FLASH_BLK_Q` | `4` (минимум 1) | `flash_capi.cpp:8275`, `flash_pp.cpp:1244` | квант числа черновиков (кратно 4 → меньше форм графов); `1` = любое число |
| `FLASH_LK_AIMD` | `0` | `flash_capi.cpp:8255` | адаптивное окно по факту приёма (нужен `FLASH_BLK_LMAX` как потолок) |
| `FLASH_LK_WMIN` | `8` | `flash_capi.cpp:8256` | нижняя граница AIMD |
| `FLASH_LK_WMAX` | `48`, clamp `<= MAXP-1` | `flash_capi.cpp:8257` | верхняя граница AIMD |
| `FLASH_LK_WDEF` | `16` | `flash_capi.cpp:8258` | стартовое окно AIMD (измеренный оптимум холодного запроса) |
| `FLASH_LK_STATS` | `0` | `flash_capi.cpp:7860` | печатать `[lkstats]` |
| `FLASH_LK_STATS_EVERY` | `256` | `flash_capi.cpp:7859` | шагов между строками `[lkstats]` |

Формат строки (проверено, `flash_capi.cpp:7896`):

```
[lkstats] corpus=<токенов в кольце rank0> corpusf=<то же на последнем rank> picks=<всего> corpus_picks=<из кольца>
          steps=<шагов> lookup_share=<доля шагов с lookup> offered=<предложено> accepted=<принято>
          accept_rate=<0..1> rows/step=<строк на шаг> match_mean=<ср. матч> match_max=<макс>
          uploads=<загрузок> upload_mb=<МБ>
```

`summary.py` печатает из неё `picks`, `accept_rate`, `rows/step`, `match_mean/max` — но см. §11.1:
регэксп сломан.

### 4.2 MTP / PP / слоты

| переменная | default | где | смысл |
|---|---|---|---|
| `FLASH_MTP_K` | `3` | `flash_capi.cpp:4775` | потолок черновиков на шаг в движке; `--mtp-k` клипается им (`:6607`) |
| `FLASH_PP_LAYERS` | нет (планировщик) | `flash_pp.cpp:1604`, `pp_plan.h:51,225` | слоёв на стадию; сумма обязана быть `kLayers` = **40** (QE_Q35); `23,17`, `20,20` |
| `FLASH_MAX_SEQS` | `16` (если не выбран small-card профиль) | `flash.h:231` | слотов; `kMaxSlots = 32` (`flash.h:180`) |
| `FLASH_BATCH_K1_N` | `4` на QE_Q35, иначе `0` | `flash_capi.cpp:8406,8408` | при `n >= N` шаг делает `k=1` на слот; для широкой верификации ставить `0` |
| `FLASH_PAR` | не задан = `AUTO` в сервере, `TP` в `flash_run` | `pp_plan.h:38-44`, `flash_capi.cpp:4527` | `tp` / `pp` / `pp_prefill` / `pptp` / `auto` |
| `FLASH_KV_ARCHIVE_GB` | fallback `48.0` | `flash_capi.cpp:623` | хост-бюджет архива KV; заданный env перекрывает план |
| `FLASH_PREFIX_GB` | fallback `8.0` | `flash_capi.cpp:629` | закреплённые префиксы (system-end); env перекрывает план |

### 4.3 DFlash2

| переменная | default | где | смысл |
|---|---|---|---|
| `FLASH_DFLASH` | `dfl_default()` = `1` (0 на «маленькой» карте) | `flash.h:210`, `flash.cu:1974` | драфтер DFlash2 вместо MTP |
| `FLASH_DFLASH_PP` | `0` | `flash_batch.cuh:804-805` | `1` — шаг драфтера **в** графе; `2` — вне графа (пошаговый host-протокол); `3` — вне графа без D2H |
| `FLASH_DFLASH_MODEL` | `<model dir>/dflash2/model.safetensors`, иначе сосед `Qwen4-35B-A3B-DFlash2/model.safetensors` | `flash.cu:1981-1992` | вес драфтера |
| `FLASH_DFLASH_DEBUG` | `0` | `flash_dfl.cuh:1116,1144` | строки `dfl*` о кольце/окне/цепочке |
| `FLASH_DFLASH_B` | `8` при `FLASH_DFLASH_ADAPT=1`, иначе `6` | `flash_dfl.cuh:1053` | размер блока (0..B-1 черновиков) |
| `FLASH_DFLASH_ADAPT` | `1` | `flash_dfl.cuh:1051` | блок сам выбирает число черновиков по стоимости |

### 4.4 прочее

`MAXP = MAXM = 64`, `kMaxSlots = 32` (`flash.h:172,180,248`) — то есть потолок строк одного
verify-шага 64, а `FLASH_BLK_LMAX` режется до 63: арм «W64» физически работает как **63** черновика
(якорь + 63 = 64 строки = ровно `MAXM`). `QE_CORPUS_FLUSH_S=900`, `QE_CORPUS_KEEP_TOKENS=0 →
FLASH_CORPUS → 4 000 000` (`server/app.py:485,511`).

---

## 5. измерения

Общий каркас у всех: массив `BASE` (PP-сплит) + массив `LK` (корпус/lookup) + функция `run()`, которая
чистит свой каталог корпуса, зовёт `ab.py` и спит 3–5 с. Ниже для каждого скрипта — назначение,
точная инвокация, env по группам и что он пишет.

Группы env (дальше ссылаюсь на них):

* **PP split** — `FLASH_PAR=pp`, `FLASH_PP_LAYERS=23,17` (или `20,20`), `FLASH_MAX_SEQS=4`,
  `FLASH_BATCH_K1_N=0`, `FLASH_KV_ARCHIVE_GB=10`, `FLASH_PREFIX_GB=0.5`;
* **lookup corpus** — `FLASH_PP_LOOKUP=1`, `FLASH_CORPUS=33554432`, `FLASH_CORPUS_MIN=8`,
  `FLASH_CORPUS_SCAN=8388608`, `QE_CORPUS_FILE=/corpus/replies.txt`, `FLASH_LK_STATS=1`,
  `FLASH_LK_STATS_EVERY=8` (в `ladder2`/`profile` — `4`), `FLASH_BLK_HI=12` + на арм
  `FLASH_BLK_LMAX=<W>`, `FLASH_BLK_Q=1`, `FLASH_BLK_L0`, `FLASH_LK_AIMD`;
* **MTP** — `FLASH_MTP_K=2` (или 6/1) и/или `--mtp-k` в `--args`; `FLASH_DFLASH=0` = принудительно MTP;
* **DFlash2** — `--mount /data/dflash2:/dflash2:ro`, `FLASH_DFLASH=1`, `FLASH_DFLASH_MODEL=/dflash2/model.safetensors`,
  `FLASH_DFLASH_PP=1|2|3`, `FLASH_DFLASH_DEBUG=1` (последние два — отладка);
* **debug** — `FLASH_LK_STATS[_EVERY]`, `FLASH_DFLASH_DEBUG`, `--logprobs N`.

### 5.1 `matrix0a.sh` — baseline миграции на трёх сборках

Назначение: один и тот же арм на старом форке (`4a328d6`), миграции (`68e7021` → `qengine:2.3.0-mig`)
и upstream (`df5f18d` → `qengine:2.3.0-up`); проверка «миграция не регрессировала».

```bash
IMAGES='qengine:homelab-4a328d6 qengine:2.3.0-mig' SCEN=edit,edit2,fresh \
  bash bench/w64/matrix0a.sh
```

* env: `IMAGES` (default — два образа: `qengine:homelab-4a328d6 qengine:2.3.0-mig`), `SCEN`
  (default `edit,edit2,fresh`); тег арма считается из имени образа: `sed 's/.*://; s/[.]//g'`
  (`2.3.0-mig` → `230-mig`, `homelab-4a328d6` → `homelab-4a328d6`).
* арм: **PP split** + (**lookup corpus** без `FLASH_BLK_HI`); три прогона на образ: `_lkoff` (без lookup),
  `_lkon` (W по default `FLASH_BLK_LMAX`), `_lk16` (`FLASH_BLK_LMAX=16` + `FLASH_BLK_HI=12`).
* фикстуры: `SCEN`, `c=1,4`, 2 запроса, 400 токенов, порт 18070.
* пишет: `results/<tag>_lkoff.json`, `<tag>_lkon.json`, `<tag>_lk16.json` (6 групп каждый).
* статус: одноразовый baseline 0A, актуален как историческая точка; `run_all.sh` зовёт его с тремя
  образами (третий — `qengine:2.3.0-up`).

### 5.2 `matrix_w64.sh` — старый wide A/B (тёплая фикстура)

Назначение: lookup off против W8/W16/W32/W64 на широкой сборке, каждый арм со своим каталогом корпуса,
в конце — `parity.py` каждого арма против `_off`.

```bash
IMG=qengine:w64-dev TAG=w64 SCEN=edit,edit2,repeat,fresh,tool REQS=2 MAXTOK=400 CONC=1,4 \
  bash bench/w64/matrix_w64.sh
```

* env: `IMG` (default `qengine:w64-dev`), `TAG` (default `w64` — префикс имён файлов), `SCEN`
  (default `edit,edit2,repeat,fresh,tool`), `REQS` (2), `MAXTOK` (400), `CONC` (`1,4`), `TEMP` (0),
  `SEQS` (4).
* env армов: **PP split** + **lookup corpus** (LK уже с `FLASH_BLK_HI=12`); W-арм добавляет
  `FLASH_BLK_LMAX=$W` и `FLASH_BLK_Q=1`.
* пишет: `results/${TAG}_off.json`, `${TAG}_w8.json`, `_w16`, `_w32`, `_w64` (по 10 групп), в конце
  печатает `W<N> parity ok` / `W<N> PARITY FAIL` и `MATRIX_W64_DONE parity_fail=<0|1>`.
* статус: **устарел** — это тёплый A/B (`--reqs 2`, 400 токенов, `FLASH_BLK_Q=1`), на котором W32
  выглядел лучше W16; текущая лестница — `ladder2.sh` (холодная, 1 запрос, 300 токенов). Причина
  расхождения оптимумов разобрана в `docs/WIDE64.md` §7.3: ширина зависит от повторяемости контекста.
* две ловушки: (1) `FLASH_BLK_LMAX=64` клипается до 63 (`MAXP-1`), т.е. «W64» — это 63 черновика;
  (2) результаты `w64_*` сняты на старой фикстуре `repeat` (19 токенов, см. §3) — их колонка `repeat`
  не сравнима с `w64c_*`/`l2_*`. Сам скрипт после правки фикстуры корректен.

### 5.3 `ladder2.sh` — текущая лестница (ФАЙЛА НЕТ)

Назначение (по `docs/WIDE64.md` §7.2 и `aimd.sh`): холодная лестница ширины на исправленной сборке —
`lookup off / W16 / W32 / W48 / W60`, по одному запросу, без прогрева.

**Скрипт в дереве отсутствует**: `find` по `/data`, `/home` и всему репозиторию пуст, в git он никогда
не коммитился (`git log --all -- bench/w64/ladder2.sh` пуст) — файл был untracked и потерян. Контракт
восстановлен по `results/l2_*.json` (там записан весь env и `args`) и по `docs/WIDE64.md` §7.2:

```bash
IMG=qengine:w64-fix4 bash bench/w64/ladder2.sh      # реконструкция контракта, не готовый файл
```

* env: **PP split** (23/17, 4 слота, K1_N=0, MTP_K=2) + **lookup corpus** с `FLASH_LK_STATS_EVERY=4`;
  арм `l2_off` без LK, `l2_w16/w32/w48/w60` — `FLASH_BLK_LMAX=16/32/48/60` (без `FLASH_BLK_Q`, т.е.
  квант 4 по умолчанию).
* фикстуры: `--scenarios edit,repeat`, `--conc 1`, `--reqs 1`, `--warm 0`, `--max-tokens 300`, порт 18070,
  `--temperature 0`.
* пишет: `results/l2_off.json`, `l2_w16.json`, `l2_w32.json`, `l2_w48.json`, `l2_w60.json` (по 2 группы).
* в `docs/WIDE64.md` §7.2 та же лестница приведена для двух сборок (`w64-fix4` без правок аудита и
  `w64-fix5b` с ними), но JSON есть только для `w64-fix4` — числа fix5b в docs не подкреплены файлом.
* замечание: `l2_off` в docs §7.2 — 318.8 tok/s, `l2_w16` — 675.0; в `results/` сейчас 319 и 675.

### 5.4 `aimd.sh` — гибридная политика ширины

Назначение: `FLASH_LK_AIMD=1` против лучших фиксированных ширин на двух разных фикстурах — холодной
(фикстура лестницы, оптимум W16) и тёплой (фикстура matrix, шире выгоднее).

```bash
IMG=qengine:w64-aimd bash bench/w64/aimd.sh
```

* env: `IMG` (default `qengine:w64-aimd`); **PP split** + **lookup corpus** (EVERY=8, `FLASH_BLK_HI=12`).
* холодный блок (`edit,repeat`, 1 запрос, `--warm 0`, 300 токенов): `aimd_c_off`, `aimd_c_w16`,
  `aimd_c_w32`, `aimd_c_aimd` (`FLASH_BLK_LMAX=63` + `FLASH_LK_AIMD=1`).
* тёплый блок (`edit,edit2,repeat,fresh,tool`, 2 запроса, `--warm 1`, 400 токенов, `FLASH_BLK_Q=1`):
  `aimd_w_off`, `aimd_w_w16`, `aimd_w_w32`, `aimd_w_w63`, `aimd_w_aimd`.
* особенности: порт **18079** (не 18070), `--keep`, после каждого арма печатается последняя строка
  `SpecDecoding` из `docker logs`, затем контейнер сносится вручную.
* политика: `lkb::aimd_width` (`src/lk_budget.h`, юнит-тест `tests/lk_budget_unit.cpp`) — первый длинный шаг
  стартует с `FLASH_LK_WDEF` (16), полный приём удваивает окно до `FLASH_LK_WMAX`, частичный делит пополам до
  `FLASH_LK_WMIN`; `FLASH_BLK_LMAX=63` в этих армах — потолок, а не стартовое окно.
* пишет: `results/aimd_c_*.json` (2 группы) и `results/aimd_w_*.json` (5 групп).
* статус: актуальный эксперимент (продолжение `ladder2`); на момент написания файла тёплые армы ещё
  дописывались — считать `results/` живым каталогом.
* продолжение (файл появился уже в процессе работы, в план не входил): `a2.sh` —
  `IMG=qengine:w64-aimd2 bash bench/w64/a2.sh`, порт **18086**, тот же BASE/LK, холодная фикстура
  `edit,repeat` (`c=1`, 1 запрос, `--warm 0`, 300 токенов); армы `a2_w16` (фикс. 16), `a2_aimd`
  (старт с `FLASH_LK_WDEF`=16) и `a2_aimd24` (`FLASH_LK_WDEF=24`, `FLASH_LK_WMAX=32`); пишет
  `results/a2_*.json`.

### 5.5 `profile.sh` — профиль лестницы по логам

Назначение: снять по одному прогону на ширину и вытащить из `[stats] SpecDecoding` среднюю длину
приёма, принятые/черновики, число шагов и долю приёма, плюс `rows/step`/`match_mean` из `lkstats`.

```bash
IMG=qengine:w64-64-run bash bench/w64/profile.sh
```

* env: `IMG` (default `qengine:w64-64-run`); **PP split** + **lookup corpus** (EVERY=4, `FLASH_BLK_HI=12`).
* 10 армов на `edit,fresh`, `c=1`, 2 запроса, `--warm 1`, 300 токенов: `prof_off`, `prof_w8/w16/w32/w48/w60`,
  `prof_w16q`/`prof_w32q` (`FLASH_BLK_Q=4`), `prof_w32l0` (`FLASH_BLK_L0=8`), `prof_w32l04` (`FLASH_BLK_L0=4`).
* пишет: `results/prof_*.json` (2 группы) + `/tmp/profile.tsv` и печатает таблицу.
* статус: **вывод сломан** (см. §11.2): шапка на 8 колонок, `printf` на 7; числа берутся из последней
  строки лога (последний запрос), а не из группы; `ab.py` зовётся с `>/dev/null 2>&1` и без проверки
  кода возврата, поэтому умерший арм выглядит как обычная строка. Два арма оставили нулевые JSON:
  `results/prof_w32l0.json`, `results/prof_w32q.json` (0 байт). Для чисел ширины использовать
  `ladder2` + `summary.py`; сам скрипт годится только как заготовка.

### 5.6 `run_all.sh` — оркестратор старого блока

Назначение: один GPU-блок целиком — smoke, затем wide A/B, затем baseline 0A.

```bash
bash bench/w64/run_all.sh
```

* env не читает; образы зашиты: smoke и `matrix_w64` — `qengine:w64-dev`, baseline — три образа
  (`homelab-4a328d6`, `2.3.0-mig`, `2.3.0-up`).
* шаги: (1) `w64_smoke` — `repeat`, 64 токена, 1 запрос, LK с `FLASH_BLK_LMAX=64`; (2) `IMG=qengine:w64-dev
  TAG=w64 SCEN=... CONC=1,4 bash matrix_w64.sh`; (3) `IMAGES='...' SCEN=edit,edit2,fresh bash matrix0a.sh`.
  Вывод каждого шага фильтруется `grep -aE` до строк `===`/`W<N>`/итогов.
* пишет: всё, что пишут вызванные скрипты (`w64_smoke.json`, `w64_*.json`, `<tag>_lk*.json`).
* статус: оркестратор **старого** harness (`matrix_w64`), текущей лестницы (`ladder2`) и `aimd` в нём нет;
  smoke-арм снят на старой фикстуре `repeat` (19 токенов).

---

## 6. паритет

### 6.1 `parity.py` — сравнение двух JSON по запросам

Назначение: побайтовое сравнение текстов ответов двух армов (жадная генерация должна совпадать).

```bash
python3 bench/w64/parity.py bench/w64/results/base.json bench/w64/results/cand.json
```

* ключ запроса — `<scenario>/c<conc>/#<i>`; наборы ключей должны совпадать, иначе
  `different request sets: N vs M` и код 1.
* на каждом расхождении печатает `DIFF ... len X vs Y, first at N` и контекст ±40/60 символов
  (`base:`/`cand:`), в конце `cand: S identical, B different of T requests`; код 1 при любом
  расхождении, 0 при полном совпадении.
* требование: у обоих армов одинаковые `--scenarios`, `--conc`, `--reqs` (иначе ключи не сойдутся).
* ничего не пишет на диск.

### 6.2 `summary.py` — markdown-таблица по results/

Назначение: свести все армы в одну таблицу: tok/s на поток при c=1, суммарно при c=4, счётчики lookup.

```bash
python3 bench/w64/summary.py                    # все results/*.json
python3 bench/w64/summary.py l2_off l2_w16      # выбранные
```

* `OUT` фиксирован (`<bench/w64>/results`), сценарии фиксированы: `edit,edit2,repeat,fresh,tool`.
  Арм, у которого сценария нет, даёт `-`.
* c1-колонки — `per_stream_tok_s`, c4 — `agg_tok_s`; `0`/`None` печатаются как `-`.
* последняя колонка — из последней строки `lkstats`, но **регэксп сломан** (§11.1), поэтому там всегда `-`.
* ничего не пишет.

### 6.3 `lp_cmp.py` — near-tie диагностика по logprobs

Назначение: на первом разошедшемся токене показать выбранный токен и его альтернативы в обоих армах.

```bash
python3 bench/w64/lp_cmp.py bench/w64/results/lp_off.json bench/w64/results/lp_w8.json
```

* читает **первую группу первого запроса** (`groups[0].requests[0]`) — поэтому осмысленно только для
  армов `--conc 1 --reqs 1` и одного сценария; поля `lps` должны быть заполнены (`--logprobs N`).
* печатает `tokens with logprobs: N vs M`, при совпадении последовательности —
  `same token sequence (no divergence in the logprob range)` и код 0; иначе `first divergence at token N`,
  для каждого файла: предыдущие 6 токенов, выбранный токен, его logprob и top-3 альтернативы.
* ничего не пишет.

### 6.4 `parity_lp.sh` — паритет + logprobs (две части)

Назначение: (A) вероятность первого расхождения на `fresh`; (B) копирующие армы на исправленной
фикстуре: off / W8 / W16 / W32 / W43 при c=1 и c=4.

```bash
IMG=qengine:w64-dev bash bench/w64/parity_lp.sh
```

* env: `IMG` (default `qengine:w64-dev`); **PP split** + **lookup corpus** (EVERY=8, `FLASH_BLK_HI=12`).
* A: `lp_off` (без LK) и `lp_w8` (LK + `FLASH_BLK_LMAX=8`), `fresh`, 1 запрос, 200 токенов, `--logprobs 3`.
* B: `rep_w8/rep_w16/rep_w32/rep_w43` (LK + `FLASH_BLK_LMAX=$W` + `FLASH_BLK_Q=1`) и `rep_off`, `repeat`,
  `c=1,4`, 2 запроса, 400 токенов.
* пишет: `results/lp_off.json`, `lp_w8.json`, `rep_*.json`. Имена `lp_off`/`lp_w8` **совпадают** с
  `gate.sh` — второй прогон затирает первый; для хранения обеих диагностик нужен разный `--out`
  (сейчас не поддержано: `ab.py --out` есть, но скрипты его не задают).
* статус: часть A повторяет `gate.sh` (B); файлов `rep_*.json` в `results/` нет — часть B не оставила
  результатов.

### 6.5 `gate.sh` — решающий гейт корректности

Назначение: (A) lookup **включён**, но корпус пуст (матчей быть не может → форма строк как у MTP)
должен дать побайтово те же ответы, что lookup off; (B) logprobs на первом расхождении.

```bash
IMG=qengine:w64-64-run bash bench/w64/gate.sh
```

* env: `IMG` (default `qengine:w64-64-run`); **PP split**; в A `gate_off` — без lookup, `gate_on_empty` —
  LK без `FLASH_CORPUS_SCAN`/`QE_CORPUS_FILE` (т.е. пустой каталог корпуса и `FLASH_BLK_LMAX=16`,
  `FLASH_BLK_Q=1`); в B — `lp_off`/`lp_w8` с `--logprobs 3`.
* фикстуры A: `fresh,tool`, `c=1`, 2 запроса, 400 токенов; B: `fresh`, 1 запрос, 200 токенов.
* пишет: `results/gate_off.json`, `gate_on_empty.json`, `lp_off.json`, `lp_w8.json`.
* печатает `empty-corpus gate: N/M identical` (inline python) и результат `lp_cmp.py`.
* нюанс: inline python считает по ключам первого файла, поэтому лишние запросы во втором не заметит;
  ветка `for k in x: if ...: p=...` вычисляет `p`, но ничего не печатает (мёртвый код).

### 6.6 `diverge.sh` — четыре арма, разделяющие причины расхождения

Назначение: отделить «влияет сам lookup» от «влияет выделение кольца корпуса/раскладка VRAM».

```bash
IMG=qengine:w64-64-run bash bench/w64/diverge.sh
```

* env: `IMG` (default `qengine:w64-64-run`); **PP split**; `d_off` — без lookup; `d_off2` — то же ещё раз
  (контроль детерминизма); `d_ring` — `FLASH_CORPUS=33554432`, `FLASH_CORPUS_MIN=8`,
  `QE_CORPUS_FILE=/corpus/replies.txt`, но `FLASH_PP_LOOKUP=0` (кольцо выделено, lookup выключен);
  `d_on` — те же RING + `FLASH_PP_LOOKUP=1`, `FLASH_BLK_LMAX=16`, `FLASH_BLK_Q=1`.
* фикстуры: `fresh,tool`, `c=1`, 2 запроса, 400 токенов.
* пишет: `results/d_off.json`, `d_off2.json`, `d_ring.json`, `d_on.json`; в конце гоняет `parity.py`
  для пар `off/off2`, `off/ring`, `off/on` и печатает `DIVERGE_DONE`.
* статус: одноразовая диагностика (её вывод — `docs/WIDE64.md` §5.3: off/off2 4/4, off/ring 4/4,
  off/on 0/4), для повторения воспроизводима.

---

## 7. DFlash2

Общий вес: `/data/dflash2/model.safetensors` (753 МБ, block 8 = якорь + 7 черновиков, 5 tap-слоёв,
hidden 2048). Все скрипты группы монтируют его как `--mount /data/dflash2:/dflash2:ro` и задают
`FLASH_DFLASH_MODEL=/dflash2/model.safetensors`. По умолчанию в этой сборке `FLASH_DFLASH=1`
(`dfl_default()`), поэтому MTP-арм — это всегда явный `FLASH_DFLASH=0`.

### 7.1 `dfl_base.sh` — первый вопрос: грузится ли драфтер и быстрее ли он MTP

```bash
IMG=qengine:w64-64-run bash bench/w64/dfl_base.sh
```

* env: `IMG` (default `qengine:w64-64-run`); **MTP** `FLASH_MTP_K=2` + PP-часть (`FLASH_MAX_SEQS`,
  `FLASH_BATCH_K1_N`, `FLASH_KV_ARCHIVE_GB`, `FLASH_PREFIX_GB`) — **без** `FLASH_PAR` в BASE: он задаётся
  на арм; **DFlash2** для `*_dfl`.
* армы: `tp2_mtp` (`FLASH_PAR=tp`, `FLASH_DFLASH=0`), `tp2_dfl` (TP + DFlash2), `pp20_mtp`
  (`FLASH_PAR=pp`, `FLASH_PP_LAYERS=20,20`, MTP), `pp20_dfl` (PP 20/20 + DFlash2).
* фикстуры: `edit,fresh`, `c=1,4`, 2 запроса, 400 токенов, порт 18070; после каждого арма печатает
  4 строки `dflash|dfl|draft head|MTP drafts` из лога.
* пишет: `results/tp2_mtp.json`, `tp2_dfl.json`, `pp20_mtp.json`, `pp20_dfl.json`; в конце —
  `summary.py tp2_mtp tp2_dfl pp20_mtp pp20_dfl`.
* статус: исторический первый прогон. `tp2_*` записаны с `ready=false` — TP2 тогда не стартовал
  (причина найдена позже: `kMaxBatchRows`/`kH4MaxRows = 65`, см. `docs/WIDE64.md` §6a). Заменён
  `dfl_pp.sh` → `dfl_pp2.sh` → `dfl_ref.sh`.

### 7.2 `dfl_pp.sh` — DFlash2 в PP 20/20

```bash
IMG=qengine:w64-dfl bash bench/w64/dfl_pp.sh
```

* env: `IMG` (default `qengine:w64-dfl`); **PP split** с `FLASH_PP_LAYERS=20,20` (сплит, при котором все
  5 tap-слоёв попадают на последнюю стадию), `FLASH_MTP_K=2`; **DFlash2** на арм `pp20_dfl2`.
* армы: `pp20_mtp2` (`FLASH_DFLASH=0`), `pp20_dfl2` (DFlash2, без `FLASH_DFLASH_PP`).
* фикстуры: `edit,fresh`, `c=1,4`, 2 запроса, 400 токенов; `--keep`, печать строк драфтера и
  `SpecDecoding`, затем ручной `docker rm -f`.
* пишет: `results/pp20_mtp2.json`, `pp20_dfl2.json`; в конце `parity.py` между ними.
* статус: заменён `dfl_pp2.sh` (там драфтер подключён к батчевому шагу через `FLASH_DFLASH_PP=1` и k=6).

### 7.3 `dfl_pp2.sh` — DFlash2 в PP, c=1, k=6

```bash
IMG=qengine:w64-dfl2 bash bench/w64/dfl_pp2.sh
```

* env: `IMG` (default `qengine:w64-dfl2`); **PP split** 20/20, **MTP** `FLASH_MTP_K=6` + `--args --mtp-k 6`;
  **DFlash2** `FLASH_DFLASH=1`, `FLASH_DFLASH_MODEL=...`, `FLASH_DFLASH_PP=1`.
* армы: `ppk6_mtp` (`FLASH_DFLASH=0`), `ppk6_dfl`.
* фикстуры: `edit,fresh`, `c=1,4`, 2 запроса, 400 токенов; `--keep`, логи драфтера и `SpecDecoding`.
* пишет: `results/ppk6_mtp.json`, `ppk6_dfl.json`; в конце `summary.py`. Это тот прогон, где приёмлемость
  PP-пути упала до ~2.5 % (`docs/WIDE64.md` §6).

### 7.4 `dfl_ref.sh` — эталон: TP2 + PP с фиксом

```bash
IMG=qengine:w64-fix2 bash bench/w64/dfl_ref.sh
```

* env: `IMG` (default `qengine:w64-fix2`; в `results/p_*.json` записан `qengine:w64-fix4` — прогон шёл
  с override `IMG=`); два набора: `T=(tp, 4 слота, K1_N=0, KV_ARCHIVE=10, PREFIX=0.5)` и
  `P=(pp, 20,20, ...)`; **DFlash2** — `p_dfl` (плюс `FLASH_DFLASH_PP=1`).
* армы: `p_mtp` (PP 20/20, MTP), `p_dfl` (PP + `FLASH_DFLASH_PP=1`, т.е. шаг драфтера В графе).
* фикстуры: `edit,fresh`, `c=1,4`, 2 запроса, 400 токенов, `--args --mtp-k 6`; `--keep` + `docker logs`.
* пишет: `results/p_mtp.json`, `p_dfl.json`; в конце `summary.py p_mtp p_dfl`.
* **дефект**: `--mtp-k 6` при незаданном `FLASH_MTP_K` клипается движком до 3 (`flash_capi.cpp:6607`),
  т.е. подпись «k=6» в этом скрипте неверна, пока не добавить `FLASH_MTP_K=6` (как сделано в `dfl_pp2.sh`).
* второй дефект: набор `T` (TP2) объявлен, но ни один арм его не использует — TP2-эталона
  этот скрипт не снимает (см. §11.10).

### 7.5 `cmp.sh` — один и тот же вход в TP2 и PP

```bash
IMG=qengine:w64-cmp bash bench/w64/cmp.sh
```

* env: `IMG` (default `qengine:w64-cmp`; JSON снят на `qengine:w64-nb`); `COMMON` = `FLASH_MAX_SEQS=4`,
  `FLASH_BATCH_K1_N=0`, **MTP** `FLASH_MTP_K=1`, `FLASH_KV_ARCHIVE_GB=10`, `FLASH_PREFIX_GB=0.5`;
  **DFlash2** + **debug**: `FLASH_DFLASH=1`, `FLASH_DFLASH_MODEL=...`, `FLASH_DFLASH_DEBUG=1`.
* армы: `cmp_tp` (`FLASH_PAR=tp`), `cmp_pp` (`FLASH_PAR=pp`, `20,20`, `FLASH_DFLASH_PP=1`).
* фикстуры: `edit`, `c=1`, 1 запрос, `--warm 0`, 40 токенов, `--args --mtp-k 1`; `--keep`, полный лог
  в `/tmp/cmp_<arm>.log`, печать `dfldbg|SpecDecoding`.
* пишет: `results/cmp_tp.json`, `cmp_pp.json` (+ логи в `/tmp`). Диагностика к `docs/WIDE64.md` §6e.

### 7.6 `kdfix.sh` — «заполнить все запланированные строки черновиками»

```bash
IMG=qengine:w64-kd bash bench/w64/kdfix.sh
```

* env: `IMG` (default `qengine:w64-kd`; JSON на `qengine:w64-pos`); **PP split** 20/20, `COMMON` без
  `FLASH_MTP_K`; **DFlash2** `FLASH_DFLASH=1`, `FLASH_DFLASH_PP=1`, `FLASH_DFLASH_PP_NEXT=1`.
* армы: `kdfix_mtp` (`FLASH_DFLASH=0`), `kdfix_dfl`.
* фикстуры: `edit,fresh`, `c=1`, 1 запрос, `--warm 0`, 300 токенов, `--args --mtp-k 6`.
* пишет: `results/kdfix_mtp.json`, `kdfix_dfl.json`.
* **дефект**: `FLASH_DFLASH_PP_NEXT` не читается ни одним файлом `src/` (`grep -rn PP_NEXT src/` пуст) —
  это no-op, обе руки отличаются только драфтером; `--mtp-k 6` без `FLASH_MTP_K` клипается до 3 (см. §7.4).

### 7.7 `k1.sh` — шаг с одним черновиком

```bash
IMG=qengine:w64-dbg3 bash bench/w64/k1.sh
```

* env: `IMG` (default `qengine:w64-dbg3`); **PP split** 20/20; **MTP** `FLASH_MTP_K=1` + `--args --mtp-k 1`;
  **DFlash2** `FLASH_DFLASH=1`, `FLASH_DFLASH_PP=1`.
* армы: `k1_mtp` (`FLASH_DFLASH=0`), `k1_dfl`.
* фикстуры: `edit`, `c=1`, 1 запрос, 200 токенов, `--keep` + `docker logs`.
* пишет: `results/k1_mtp.json`, `k1_dfl.json`. Вывод (`docs/WIDE64.md` §6d): MTP со своим единственным
  черновиком попадает всегда, драфтер — ~21 %, значит неверен выход блока, а не верификация.

### 7.8 `dbg_pp.sh` — что видит и что черновикует блок

```bash
bash bench/w64/dbg_pp.sh        # образ зашит: qengine:w64-dbg3
```

* env: **PP split** 20/20; **DFlash2** + **debug**: `FLASH_DFLASH=1`, `FLASH_DFLASH_MODEL`, `FLASH_DFLASH_PP=1`,
  `FLASH_DFLASH_DEBUG=1`; `--args --mtp-k 6` (клипается до 3, `FLASH_MTP_K` не задан — см. §11.4).
* фикстура: `edit`, `c=1`, 1 запрос, 120 токенов, `--keep`; печатает 20 строк `dflbatch|dflpref|dflctx|dflpp-gate`
  и 3 строки `DFLASH: drafter|SpecDecoding`.
* пишет: `results/dbg_pp.json`.
* статус: диагностический, давший §6c (`batch_launch` захватывает тело в граф → host-состояние драфтера
  заморожено). Заменён `FLASH_DFLASH_PP=2`/`3` в `dfl1_*`/`pp3_*` прогонах.

---

## 8. отладка инфраструктуры

### 8.1 `tp2_probe.sh` — почему TP2 не стартует (полный лог)

```bash
bash bench/w64/tp2_probe.sh     # образ зашит: qengine:w64-dfl2, порт 18090
```

* `ab.py` не используется: прямой `docker run -d --name qe-tp2 ... -e FLASH_PAR=tp -e FLASH_MAX_SEQS=4
  -e FLASH_MTP_K=2 -e FLASH_KV_ARCHIVE_GB=10 ... --max-ctx 840K --mtp-k 2`.
* ждёт до 30×5 с `GET /v1/models`; печатает последние 40 строк лога; сносит контейнер.
* ничего не пишет в `results/` (лог только в stdout).

### 8.2 `tp2_tri.sh` — три образа, один и тот же probe

```bash
bash bench/w64/tp2_tri.sh       # образы зашиты: w64-fix :18091, w64-dfl2 :18092, 2.3.0-mig :18093
```

* для каждого образа свой порт; вердикт `UP`/`DIED`/`unknown` по `docker ps` + HTTP-коду `/v1/models`,
  затем 3 строки лога по `CUDA error|misaligned|fatal|up on|listening|v1/models`.
* ничего не пишет в `results/`.
* статус: благодаря этому найдена регрессия `kMaxBatchRows=65` (нечётное → misaligned gemv); после
  возврата 64 TP2 стартует (`w64-fix` UP, `w64-dev` DIED, `2.3.0-mig` UP — `docs/WIDE64.md` §6a).
  Для новых сборок не нужен, но воспроизводит историю.

### 8.3 `crash_repro.sh` — воспроизвести падение мигрированной сборки

```bash
bash bench/w64/crash_repro.sh   # образ зашит: qengine:2.3.0-mig, порт 18072
```

* env: **PP split** + **lookup corpus** + `FLASH_BLK_LMAX=16` (тот самый арм, где падало).
* фикстура: `edit`, `c=4`, **4 запроса**, 400 токенов, `--keep`; затем полный лог в `/tmp/crash.log`,
  `grep -anE 'CUDA error|fatal|CHECK failed|invalid'` (12 строк) и последние 2 `lkstats`.
* пишет: `results/crash2.json` + `/tmp/crash.log`.
* статус: гонка не воспроизвелась (400 токенов, приём 94.1 %, средняя длина 6.23) — дефект остался
  открытым как intermittent (`docs/WIDE64.md` §5.2, п.3).

---

## 9. регрессия

### 9.1 `reg.sh` — регрессия пути по умолчанию после WIP DFlash2

```bash
IMG=qengine:w64-dfl2 bash bench/w64/reg.sh
```

* env: `IMG` (default `qengine:w64-dfl2`); **PP split** 20/20, **MTP** `FLASH_MTP_K=2`, `FLASH_DFLASH=0`
  (WIP-код DFlash2 не должен включаться).
* фикстура: `edit,fresh`, `c=1,4`, 2 запроса, 400 токенов, порт 18070.
* пишет: `results/pp20_mtp4.json`; в конце `parity.py pp20_mtp2.json pp20_mtp4.json` — MTP-путь должен
  совпасть с армом до правок.
* статус: актуален (это регрессионный гейт для DFlash2-ветки); в docs §6 зафиксировано 8/8.

### 9.2 `gate.sh` (A) и `--target test`

* `gate.sh` часть A — семантический гейт самого lookup: при пустом корпусе включённый lookup обязан
  дать те же тексты, что выключенный. Это не юнит-тест, а проверка на живом движке.
* `docker build --target test` — юнит-гейт (ctest + python CPU), см. §1. Перед серией армов на новой
  сборке прогонять его, а не только smoke.

---

## 10. `results/`

Один файл = один арм, имя = `--name` из `ab.py` (без префикса `qe-w64-`, он только у контейнера).
Схема — §2.6. Каталог живой: прогон дописывает файлы, старые не чистятся.

### 10.1 кто что пишет

| скрипт | файлы |
|---|---|
| `matrix0a.sh` | `<tag>_lkoff.json`, `<tag>_lkon.json`, `<tag>_lk16.json`; tag: `homelab-4a328d6`, `230-mig`, `230-up` |
| `matrix_w64.sh` | `${TAG}_off.json`, `${TAG}_w8.json`, `_w16`, `_w32`, `_w64` (TAG `w64` или `w64c`) |
| `ladder2.sh` (нет файла) | `l2_off.json`, `l2_w16/w32/w48/w60.json` |
| `aimd.sh` | `aimd_c_off/w16/w32/aimd.json`, `aimd_w_off/w16/w32/w63/aimd.json` |
| `a2.sh` | `a2_w16.json`, `a2_aimd.json`, `a2_aimd24.json` |
| `profile.sh` | `prof_off.json`, `prof_w8/w16/w32/w48/w60.json`, `prof_w16q/w32q.json`, `prof_w32l0/w32l04.json` |
| `run_all.sh` | `w64_smoke.json` + всё от `matrix_w64.sh` и `matrix0a.sh` |
| `gate.sh` | `gate_off.json`, `gate_on_empty.json`, `lp_off.json`, `lp_w8.json` |
| `parity_lp.sh` | `lp_off.json`, `lp_w8.json`, `rep_w8/w16/w32/w43.json`, `rep_off.json` |
| `diverge.sh` | `d_off.json`, `d_off2.json`, `d_ring.json`, `d_on.json` |
| `dfl_base.sh` | `tp2_mtp.json`, `tp2_dfl.json`, `pp20_mtp.json`, `pp20_dfl.json` |
| `dfl_pp.sh` | `pp20_mtp2.json`, `pp20_dfl2.json` |
| `dfl_pp2.sh` | `ppk6_mtp.json`, `ppk6_dfl.json` |
| `dfl_ref.sh` | `p_mtp.json`, `p_dfl.json` |
| `cmp.sh` | `cmp_tp.json`, `cmp_pp.json` |
| `kdfix.sh` | `kdfix_mtp.json`, `kdfix_dfl.json` |
| `k1.sh` | `k1_mtp.json`, `k1_dfl.json` |
| `dbg_pp.sh` | `dbg_pp.json` |
| `reg.sh` | `pp20_mtp4.json` |
| `tp2_probe.sh`, `tp2_tri.sh` | ничего (только stdout) |

### 10.2 состояние на 2026-12-13 (81 файл, 2.0 МБ)

* **пустые (0 байт)**: `prof_w32l0.json`, `prof_w32q.json` — армы умерли, `profile.sh` этого не заметил.
* **с `ready=false`**: `tp2_mtp.json`, `tp2_dfl.json` — TP2 тогда не поднимался (ожидаемо).
* **старая фикстура `repeat`** (`out_tokens=19`): `w64_smoke`, `w64_off`, `w64_w8/w16/w32/w64`.
  У `w64c_*` (второй прогон, `TAG=w64c`, `FLASH_BLK_Q=1`) уже 400 токенов.
* **без скрипта в этом каталоге** (ad-hoc прогоны `ab.py`): `smoke`, `crash`, `dfl1_mtp/dfl1_in/dfl1_out`
  (`FLASH_DFLASH_PP=2`), `dflx_edit/dflx_fresh` (`w64-pos`), `pp3_mtp/pp3_dfl` (`FLASH_DFLASH_PP=3`),
  `tr_in/tr_out`. Их числа используются в `docs/WIDE64.md` §7.4, но воспроизводить их нечем — скрипта нет.
* `cmp_*`, `kdfix_*`, `p_*` сняты не на том образе, что стоит default в скрипте (см. §7.4–7.6): доверять
  полю `image` в JSON, а не default-образу скрипта.

### 10.3 что чем заменено

| устарело | чем заменено | почему |
|---|---|---|
| `matrix_w64.sh` (тёплый A/B, 400 токенов, `BLK_Q=1`) | `ladder2.sh` (холодная лестница, 300 токенов) | разные фикстуры дают разный оптимум ширины (`docs/WIDE64.md` §7.3) |
| `ladder2.sh` | `aimd.sh` (та же холодная фикстура + политика `FLASH_LK_AIMD`) | следующий шаг после лестницы |
| `parity_lp.sh` часть B (`rep_*`) | `matrix_w64.sh` / `ladder2.sh` | результатов `rep_*` нет |
| `gate.sh` часть B (`lp_*`) | `parity_lp.sh` часть A | те же имена армов и та же диагностика — дубликат |
| `dfl_base.sh` | `dfl_pp.sh` → `dfl_pp2.sh` → `dfl_ref.sh` | TP2 тогда не стартовал, PP-путь ещё не был подключён |
| `dfl_pp.sh` | `dfl_pp2.sh` | добавлены `FLASH_DFLASH_PP=1` и k=6 |
| `kdfix.sh` | `cmp.sh`, `dbg_pp.sh` | `FLASH_DFLASH_PP_NEXT` не существует, гипотеза проверена иначе |
| `k1.sh`, `cmp.sh`, `dbg_pp.sh` | вывод в `docs/WIDE64.md` §6d–6f (нужен транспорт tap-строк) | диагностика закончена |
| `tp2_probe.sh`, `tp2_tri.sh` | не нужны после фикса `kMaxBatchRows=64` | TP2 стартует |
| `profile.sh` | `ladder2.sh` + `summary.py` | вывод сломан (§11.2) |
| `run_all.sh` | — (сам оркестратор старого набора) | `ladder2`/`aimd` в него не входят |

---

## 11. Известные дефекты (проверено по коду и запуском)

1. **`summary.py:26` — сломанный регэксп.** В шаблоне `picks=(d+) ... match_max=(d+)` потеряны
   обратные слэши: `(d+)` — это литерал `d`, а не цифры. Поэтому последняя колонка «lookup» всегда `-`
   (проверено: `python3 bench/w64/summary.py l2_off l2_w16` → прочерк). Чинится заменой на `(\d+)`
   в четырёх местах.
2. **`profile.sh` — вывод и молчаливые отказы.** Шапка (`profile.sh:41`) перечисляет 8 колонок
   (`name mean_acc accepted steps accept_rate rows/step match_mean`), а `printf` (`:26`) печатает 7:
   `rows/step` и `match_mean` склеены в одно поле, а последним идёт первые 40 символов лога — то есть
   подписи не соответствуют значениям. Числа берутся из **последней** строки `SpecDecoding`
   (последний запрос), а не из группы. `ab.py` вызывается с `>/dev/null 2>&1` (`:17`) и без проверки
   кода возврата — умерший арм выглядит как обычная строка, а JSON остаётся нулевым
   (`prof_w32l0.json`, `prof_w32q.json`). Сами `sed`-шаблоны (`:21-25`) формату `server/engine_stats.py`
   (`:76-80`) соответствуют — сломана не регулярка, а агрегация и вывод.
3. **`kdfix.sh`: `FLASH_DFLASH_PP_NEXT` не существует.** `grep -rn PP_NEXT src/` пуст; переменная
   нигде не читается, арм — no-op по задуманному признаку.
4. **`--mtp-k` клипается `FLASH_MTP_K`.** `flash_capi.cpp:6607` (`e->k = min(k, min(e->kmax, MAXP-1))`),
   `e->kmax = env_int("FLASH_MTP_K", 3)` (`:4775`). Скрипты `dfl_ref.sh`, `kdfix.sh`, `dbg_pp.sh`
   передают `--mtp-k 6` (или 1), не задавая `FLASH_MTP_K`, — фактически идёт 3. Правильно сделано в
   `dfl_pp2.sh` (`FLASH_MTP_K=6` + `--mtp-k 6`) и `k1.sh` (`FLASH_MTP_K=1` + `--mtp-k 1`).
5. **`FLASH_BLK_LMAX` > 63 не существует.** `clamp(..., 0, MAXP-1)`, `MAXP=64` (`flash_seq.cu:348`,
   `flash.h:248`), поэтому арм `W64` = 63 черновика. `W60`, `W48` — как написано. Это же объясняет,
   почему в `aimd.sh` «широкий» арм стоит `FLASH_BLK_LMAX=63`.
6. **`gate.sh` — мёртвый код в inline python.** В цикле по расхождениям вычисляется `p`, но не печатается
   (`gate.sh:39-41`); остаётся только счётчик `N/M identical`.
7. **Коллизия имён `lp_off`/`lp_w8`** у `gate.sh` и `parity_lp.sh`: второй прогон молча затирает
   результаты первого (общий `--out`).
8. **Дерево содержит незакоммиченную фичу `[w64-aimd]`.** `git diff` даёт `src/flash/flash_capi.cpp` (+14),
   `src/lk_budget.h` (+16, `aimd_width`) и `tests/lk_budget_unit.cpp` (+39); `brows()` зовёт
   `lkb::aimd_width(q.blk_last, q.blk_full, wmin, wmax, wdef)` (`flash_capi.cpp:8260-8262`). Образ
   `qengine:w64-aimd` собран из этого состояния, и юнит-тест политики лежит в дереве — но в git правка не
   закоммичена: при пересборке образа для `aimd.sh` это надо помнить (и прогнать `--target test`, тест там).
   Замечание: комментарий в `flash_capi.cpp:8252` обещает «the first long step ... starts at the maximum»,
   а `aimd_width` стартует с `wdef` = `FLASH_LK_WDEF` (16); правильный ориентир — код `src/lk_budget.h`.
9. **`ladder2.sh` и `change.sh` отсутствуют** (§5.3, §12).
10. **`dfl_ref.sh`: набор `T` (TP2) объявлен, но не используется.** В скрипте две env-группы, `T=(tp ...)` и `P=(pp 20,20 ...)`, а оба арма (`p_mtp`, `p_dfl`) собраны только из `P`; заголовок обещает «TP2, the supported single-sequence path», но TP-арма в скрипте нет. Эталонные TP2-числа `docs/WIDE64.md` §6a сняты не этим файлом.

---

## 12. Что не проверено / чего нет

* **`ladder2.sh`** — файла нет ни на диске, ни в git; контракт в §5.3 восстановлен по `results/l2_*.json`
  и `docs/WIDE64.md` §7.2. Числа `w64-fix5b` из docs §7.2 не подкреплены JSON.
* **`change.sh`** — файла нет и нет ни одного упоминания в репозитории (`grep -rn change.sh` пуст).
  Назначение неизвестно; вероятно, планировался для снятия/сравнения изменений между армами.
  Пока не восстановлен — в руководстве не описан.
* **Образы из старых прогонов** (`w64-fix`, `w64-fix2`, `w64-64`, `w64-64-run`, `w64-dbg`, `w64-dbg2`,
  `w64-nb`, `w64-num`, `w64-cap`, `w64-cp1`, `w64-vn`, `w64-vn3`, `w64-final-test`) в дереве не
  зафиксированы: тег ↔ коммит нигде не записан, воспроизводимость старых армов ограничена.
* **Числа DFlash2 в PP** (2.5 %, 5.2 %, 31 %, 77.3 %) взяты из `docs/WIDE64.md` §6 и JSON-файлов,
  но часть прогонов сделана ad-hoc (см. §10.2) — скрипта, который их повторяет один-в-один, нет.
* **Каталог и `results/` живые**: на момент написания 81 JSON (часть `aimd_w_*` ещё дописывалась), а
  `a2.sh` появился уже во время работы; перед прогоном сверяться с `ls`, а не с этим текстом.
* **`results/`**: перед сравнением проверять `stamp` и `ready` в JSON.

---

## 13. Быстрый указатель

| файл | одна строка | пишет |
|---|---|---|
| `ab.py` | один арм: контейнер → фикстуры → JSON | `results/<name>.json` |
| `fixtures.py` | детерминированные промпты 5 сценариев | — |
| `parity.py` | побайтовое сравнение двух JSON | — (exit 1) |
| `summary.py` | markdown-таблица по results/ | — |
| `lp_cmp.py` | near-tie по logprobs на первом расхождении | — |
| `matrix0a.sh` | baseline трёх сборок | `<tag>_lk{off,on,16}.json` |
| `matrix_w64.sh` | старый wide A/B off/W8/W16/W32/W64 + parity | `${TAG}_*.json` |
| `ladder2.sh` | текущая лестница off/W16/W32/W48/W60 (файла нет) | `l2_*.json` |
| `aimd.sh` | AIMD против фиксированных ширин, холодная и тёплая фикстуры | `aimd_*.json` |
| `a2.sh` | холодная проверка AIMD (старт 16) против фикс. 16 (порт 18086) | `a2_*.json` |
| `profile.sh` | профиль по логам (вывод сломан) | `prof_*.json`, `/tmp/profile.tsv` |
| `run_all.sh` | smoke + matrix_w64 + matrix0a | `w64_smoke.json` + … |
| `gate.sh` | пустой корпус vs lookup off + logprobs | `gate_*.json`, `lp_*.json` |
| `parity_lp.sh` | logprobs-паритет + копирующие армы | `lp_*.json`, `rep_*.json` |
| `diverge.sh` | 4 арма: lookup vs кольцо корпуса | `d_*.json` |
| `dfl_base.sh` | грузится ли драфтер (TP2/PP) | `tp2_*.json`, `pp20_*.json` |
| `dfl_pp.sh` | DFlash2 в PP 20/20 | `pp20_mtp2.json`, `pp20_dfl2.json` |
| `dfl_pp2.sh` | DFlash2 в PP, k=6 | `ppk6_*.json` |
| `dfl_ref.sh` | эталон TP2/PP с фиксом | `p_*.json` |
| `cmp.sh` | один вход в TP2 и PP (debug) | `cmp_*.json`, `/tmp/cmp_*.log` |
| `kdfix.sh` | «все строки черновиками» (no-op env) | `kdfix_*.json` |
| `k1.sh` | шаг с одним черновиком | `k1_*.json` |
| `dbg_pp.sh` | что видит и черновикует блок | `dbg_pp.json` |
| `tp2_probe.sh` | почему TP2 не стартует | — |
| `tp2_tri.sh` | тот же probe на трёх образах | — |
| `crash_repro.sh` | воспроизвести падение 2.3.0-mig | `crash2.json`, `/tmp/crash.log` |
| `reg.sh` | регрессия MTP-пути после WIP DFlash2 | `pp20_mtp4.json` |

