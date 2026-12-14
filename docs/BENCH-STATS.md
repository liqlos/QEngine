# BENCH-STATS: повторы, рандомизация и CI для A/B на tok/s и goodput

Этот документ — про то, как не назвать шум открытием. Два инструмента:

* `bench/w64/abrun.sh` — гоняет один и тот же набор армов R раз в **рандомизированном
  перемежающемся порядке** (полноблочная схема), по одному процессу `ab.py` на прогон,
  со своим контейнером, своим пустым каталогом корпуса и своим портом; в конце сам
  зовёт `stats.py`;
* `bench/w64/stats.py` — читает готовые JSON (схемы `ab.py` и `bench/agentload.py`
  различаются и определяются по ключам), группирует по арму и печатает
  n / mean / stdev / стандартную ошибку / 95 % CI, а для двух армов — Welch t-test и
  bootstrap-CI разницы. Docker и GPU ему не нужны.

Правило, ради которого всё сделано:

> **Never call a difference unless its CI excludes zero AND the configs match.**
>
> Разницу нельзя называть, пока её 95 % CI не исключает ноль **и** конфиги прогонов не
> совпадают. Всё остальное — «шум», «пограничное» или «отказ», а не результат.

---

## 0. TL;DR

1. **Один прогон на арм — не измерение.** Наш шум между независимыми прогонами —
   5–20 % (§2), поэтому эффект 6 % на одном прогоне невидим: он меньше дрожания.
2. `abrun.sh` делает R повторов каждого арма **полными блоками**: каждый арм ровно
   один раз за раунд, порядок внутри раунда шаффлится сидом; раунд — блок, который
   снимает медленный дрейф. План печатается **до** запуска, `--dry-run` показывает его
   без запуска и без записи файлов.
3. `stats.py` даёт по арму `n, mean, stdev, se, 95 % CI, min/max` и сравнение двух
   армов: `Welch t` + `bootstrap CI разницы` (10000 ресэмплов, сид фиксирован).
   Он **отказывается** сравнивать армы с разными записанными конфигами (кроме
   `--force`) и армы с `n < 2`, и печатает причину отказа.
4. Вердикт `DIFFERENT` — только если CI разницы не содержит нуля, Welch `p < alpha`
   **и** конфиги совпали. Всё прочее — `BORDERLINE`, `NO DIFFERENCE` или `REFUSED`;
   `FORCED` (после `--force` при разных конфигах) нельзя цитировать.
5. Минимум для эффекта ~10 % при нашем σ ≈ 5 % — **5 прогонов на арм**; для 6 % —
   **12**. Таблица минимального детектируемого эффекта — §3.

---

## 1. Почему повторы и рандомизация

### 1.1 Дрейф складывается с армом, если порядок фиксирован

Источники дрейфа на этом стенде медленные и монотонные: нагрев карт и троттлинг,
соседи по GPU (другие тенанты), раскладка VRAM и фрагментация, page cache, состояние
корпусного кольца, время суток и общая загрузка хоста. В последовательности
`A A A B B B` дрейф систематически попадает в арм B: если стенд к концу кампании
«уплыл» на 3 %, это ровно 3 % «эффекта» B.

Рандомизация не убирает дрейф из дисперсии — она убирает его **смещение**: каждый арм
одинаково часто оказывается в начале, середине и конце кампании. Дисперсия от этого
не падает (CI не сужается), но перестаёт складываться с лечением.

### 1.2 Полноблочный порядок (randomized complete block)

`abrun.sh` строит план так: для каждого раунда `r = 1..R` берётся список армов,
перемешивается одним сидом (`--seed`, по умолчанию 1234) и выполняется целиком.
Свойство: **каждый арм ровно один раз за раунд**, поэтому внутри любого блока
(раунда) все армы видят одно и то же состояние стенда, а порядок внутри блока
случаен. План воспроизводим: тот же `--seed` и тот же набор армов дают тот же порядок,
и он печатается до первого `docker run`.

### 1.3 Свежесть на каждый прогон

У каждого прогона свой контейнер `qe-w64-ab_<run>_<arm>_r<rep>`, свой **пустой**
каталог корпуса `/tmp/qe-corpus/...` и свой **порт** (`18110 + 2·k`, шаг 2 — пара
P/P+1, чтобы соседние прогоны не делили сокет). `docker rm -f` висит в `trap` на
EXIT/INT/TERM, поэтому контейнер убирается и при падении прогона, и при Ctrl-C.
Так кольцо корпуса, состояние слотов, кэши и раскладка VRAM не переезжают из прогона
в прогон (BENCH-AGENTLOAD §5.1 — главная ловушка стенда).

### 1.4 Единица анализа — прогон, а не запрос

Запросы внутри прогона делят один сервер, одно кольцо корпуса и одно тепловое
состояние, поэтому они не независимы. `stats.py` считает выборкой **прогон (один
JSON)**: 2 запроса × 3 прогона — это `n = 3`, а не 6. Иначе CI схлопнется на
внутризапросной корреляции и покажет значимость там, где её нет.

---

## 2. Наш измеренный шум

**(а) goodput, три прогона арма lookup off** (`bench/w64/results/e1_off_s11.json`,
`e1_off_s12.json`, `e1_off_s13.json`; одинаковые image/env/микс/tasks/max_tokens/
slots, отличаются только `config.seeds = 11/12/13`):

| прогон | tasks/hour |
|---|---|
| e1_off_s11 | 1919.73 |
| e1_off_s12 | 1737.95 |
| e1_off_s13 | 1751.46 |

mean **1803.05**, stdev **101.27**, CV **5.6 %**, размах **10.1 %**, 95 % CI
**±14.0 %** (t, df = 2). То есть три прогона одного и того же арма дают интервал
шириной почти 30 % — на нём 6 % не видны.

**(б) холодная лестница, W16, фикстура `edit`, c = 1:** **675.0 tok/s**
(`l2_w16.json`) и **707.1 tok/s** (`c_w16.json`) — **4.8 %** между двумя сериями.
Часть этого разброса — дрейф/различия серий (разные reqs и сборки), то есть это
оценка сверху; `abrun.sh` убирает и этот конфаундер.

**(в) повторные прогоны в одном контейнере** (`o_2020_01/_10`, `o_2330_01/_10`:
edit 317.0/316.3, fresh 324.0/321.2, 316.0/317.0, 323.5/322.5) — **0.2–0.9 %**.
Это нижняя граница шума (нет перезапуска, нет нового корпуса); на неё нельзя
опираться в A/B между разными контейнерами.

**Вывод:** между независимыми прогонами мы наблюдаем **5–20 %** (на goodput CV 5.6 %,
на tok/s до 4.8 % между сериями, на широких армах больше). Поэтому «+6 %» с одного
прогона — это шум, а не эффект.

---

## 3. Минимальный детектируемый эффект (MDE)

Обозначения: `n` — прогонов **на арм**, `σ_rel` — относительное стандартное
отклонение между прогонами (то, что печатает `stats.py` как `stdev / mean`),
`α = 0.05`, мощность `1 − β = 0.80`, две независимые выборки по `n`, t-приближение
с `df = 2n − 2`:

    MDE_rel ≈ ( t(0.975, 2n−2) + t(0.80, 2n−2) ) · σ_rel · sqrt(2 / n)

Для `n > 30` t сходится к нормальному:

    MDE_rel ≈ (1.96 + 0.842) · σ_rel / sqrt(n) = 3.96 · σ_rel / sqrt(n)

Таблица (значения — MDE в % от среднего):

| σ_rel | n = 3 | n = 5 | n = 10 |
|---|---|---|---|
| **5 %** | 15.2 | 10.1 | 6.6 |
| **10 %** | 30.4 | 20.2 | 13.3 |
| **20 %** | 60.7 | 40.4 | 26.5 |

Следствия, которые надо помнить до запуска кампании:

* Эффект **6 %** при σ = 5 % требует **12 прогонов на арм** (при n = 10 MDE = 6.6 %,
  при n = 11 — 6.3 %). При σ = 10 % — 45 прогонов, при σ = 20 % — около 176.
* Эффект **10 %** при σ = 5 % требует 5 прогонов; при σ = 10 % — 16–17.
* CI одного арма при n = 3 и σ = 5.6 % — ±14 % (ровно то, что в §2а).
* Больше запросов **внутри** прогона MDE не уменьшает: n — это число прогонов.
* Total прогонов = n × (число армов); для пары A/B при n = 5 это 10 запусков
  контейнера.

---

## 4. Команды

### 4.1 `stats.py` — статистика по готовым JSON

    python3 bench/w64/stats.py RESULT.json... --metric METRIC
        [--scenario S] [--conc C] [--baseline ARM] [--json OUT] [--force]
        [--seed N] [--resamples N] [--alpha X]
        [--arm-field FIELD] [--arm-regex REGEX] [--show-values]

* `RESULT.json...` — файлы, каталоги или glob-ы; дубликаты путей схлопываются.
* `--metric` — обязателен. Для agentload: `tasks_per_hour` (алиас `goodput_tph`),
  `ttcs_p50_s`, `ttcs_p95_s`, `ttft_p50_s`, `success_rate`, `tokens_per_task`,
  `queue_p95_s`, `starvation_total_s`, `solved`, `wall_s` и т. п., либо явный путь
  `latency.ttcs_p95_s`. Для `ab.py`: `per_stream_tok_s` (алиас `tok_s`),
  `agg_tok_s`, `ttft_p50_s`, `ttft_p95_s`, `tok_s_p50`, `wall_s`, `out_tokens`,
  `requests`; группа выбирается `--scenario` и `--conc`.
* `--baseline ARM` — с чем сравнивать; обязателен, если армов больше двух.
* `--force` — сравнить вопреки различию конфигов; вердикт помечается `FORCED`
  и цитировать его нельзя.
* `--json OUT` — машинный вывод (arms с values/files/config, comparisons,
  warnings, exit_code).
* `--arm-field / --arm-regex` — если имя арма не в поле `arm` и не в имени файла
  (по умолчанию: `arm` → `name` → имя файла без хвоста `_s11`/`_r2`).
* `--show-values` — напечатать каждый прогон и его значение.

Примеры:

    # three off-seed goodput runs (agentload schema)
    python3 bench/w64/stats.py bench/w64/results/e1_off_s1*.json \
        --metric tasks_per_hour --show-values

    # one slice of an abrun campaign (ab.py schema): edit, c=1, vs arm off
    python3 bench/w64/stats.py bench/w64/results/ab_demo1_*.json \
        --metric per_stream_tok_s --scenario edit --conc 1 --baseline off \
        --json bench/w64/results/ab_demo1_stats.json

    # compare two legacy files whose env difference IS the treatment
    python3 bench/w64/stats.py a.json b.json --metric per_stream_tok_s \
        --scenario edit --conc 1 --force

Коды возврата: `0` — ок; `2` — ошибка ввода (нечитаемый JSON, неизвестная метрика,
неоднозначная группа); `3` — конфиги разные, сравнение отклонено; `4` — нельзя
сравнивать, у арма `n < 2`.

### 4.2 `abrun.sh` — R повторов в рандомизированном порядке

    bash bench/w64/abrun.sh --image IMG (--arm 'name|ENV=VAL|...')... [options]
        [--arms-file FILE] [--reps R] [--seed N] [--env K=V]...
        [--scenarios LIST] [--conc LIST] [--reqs N] [--max-tokens N]
        [--warm N] [--temperature X] [--gpus LIST] [--ab-args STRING]
        [--run NAME] [--out DIR] [--baseline ARM] [--metric M]
        [--stat-scenario S] [--stat-conc C] [--no-stats] [--dry-run]
        [--keep-going] [--python PATH] [-- EXTRA...]

Семантика, которую важно понять до запуска:

* **`--env` — общий базовый env** для всех армов. Он записывается в
  `plan.base_env` и `stats.py` жёстко проверяет его совпадение между армами.
* **env после `name|` — это лечение** (например `FLASH_PP_LOOKUP=1`,
  `FLASH_BLK_LMAX=16`). Он записывается в `plan.arm_env`, между армами может
  различаться и печатается как `treatment`, а не как несовпадение конфигов.
  Если арм переопределяет ключ из `--env`, переопределение считается лечением.
* `--reps R` — прогонов на арм; R ≥ 2 обязательно (иначе нет stdev и CI), для
  эффекта 10 % при σ = 5 % нужно R = 5 (см. §3).
* `--scenarios/--conc/--reqs/--max-tokens/--warm/--temperature/--gpus/--ab-args` —
  ровно те же флаги `ab.py`, один набор на всю кампанию; все они записываются в
  `plan` и проверяются при сравнении.
* `--dry-run` — напечатать план (порядок, порты, каталоги, имена результатов) и
  выйти; docker и запись файлов не трогаются.
* `--keep-going` — продолжать план после упавшего прогона (план тогда неполный,
  и `stats.py` откажется сравнивать арм с `n < 2`).
* `-- EXTRA...` — остальные аргументы уходят в `ab.py` без изменений.

Сначала план, потом запуск:

    bash bench/w64/abrun.sh --dry-run --image qengine:w64-hc40 --reps 5 --seed 1234 \
      --run e2a --scenarios edit,edit2,repeat,fresh --conc 1,4 --reqs 2 --max-tokens 400 \
      --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 \
      --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 \
      --env FLASH_PREFIX_GB=0.5 \
      --arm 'off' \
      --arm 'w16|FLASH_PP_LOOKUP=1|FLASH_CORPUS=33554432|FLASH_CORPUS_MIN=8|FLASH_CORPUS_SCAN=8388608|QE_CORPUS_FILE=/corpus/replies.txt|FLASH_LK_STATS=1|FLASH_BLK_HI=12|FLASH_BLK_Q=1|FLASH_BLK_LMAX=16'

Вот как выглядит план (пример вывода с `--dry-run` для двух армов; полный план печатается всегда, до первого `docker run`):

    abrun: image=qengine:w64-hc40  reps=3  seed=1234  run=demo1
           scenarios=edit,edit2,repeat,fresh  conc=1,4  reqs=2  max_tokens=400  warm=1  temperature=0.0
           base env (shared, hard-checked by stats.py): FLASH_PAR=pp FLASH_PP_LAYERS=23,17 FLASH_MAX_SEQS=4 FLASH_BATCH_K1_N=0 FLASH_MTP_K=2
           arms (the env after '|' is the treatment and may differ):
             off  <- off
             w16  <- w16|FLASH_PP_LOOKUP=1|FLASH_BLK_LMAX=16|FLASH_CORPUS=33554432
    
    plan: 2 arm(s) x 3 rep(s) = 6 runs
    execution order: randomized complete blocks (every arm once per round, each
    round reshuffled from seed 1234, so drift cannot align with an arm):
      #     round  arm         port    corpus dir                                            result
      1     1      off         18110   /tmp/qe-corpus/ab_demo1_off_r1                        /data/qe-wt/mig230/bench/w64/results/ab_demo1_off_r1.json
      2     1      w16         18112   /tmp/qe-corpus/ab_demo1_w16_r1                        /data/qe-wt/mig230/bench/w64/results/ab_demo1_w16_r1.json
      3     2      w16         18114   /tmp/qe-corpus/ab_demo1_w16_r2                        /data/qe-wt/mig230/bench/w64/results/ab_demo1_w16_r2.json
      4     2      off         18116   /tmp/qe-corpus/ab_demo1_off_r2                        /data/qe-wt/mig230/bench/w64/results/ab_demo1_off_r2.json
      5     3      w16         18118   /tmp/qe-corpus/ab_demo1_w16_r3                        /data/qe-wt/mig230/bench/w64/results/ab_demo1_w16_r3.json
      6     3      off         18120   /tmp/qe-corpus/ab_demo1_off_r3                        /data/qe-wt/mig230/bench/w64/results/ab_demo1_off_r3.json
    
    compact order: r1:off  r1:w16  r2:w16  r2:off  r3:w16  r3:off  
    
    effective env per arm (base env + arm env; an arm entry overrides base):
        off: FLASH_PAR=pp FLASH_PP_LAYERS=23,17 FLASH_MAX_SEQS=4 FLASH_BATCH_K1_N=0 FLASH_MTP_K=2
        w16: FLASH_PAR=pp FLASH_PP_LAYERS=23,17 FLASH_MAX_SEQS=4 FLASH_BATCH_K1_N=0 FLASH_MTP_K=2 FLASH_PP_LOOKUP=1 FLASH_BLK_LMAX=16 FLASH_CORPUS=33554432
    
    dry-run: nothing was executed and nothing was written.
    stats.py would then run:
      python3 /data/qe-wt/mig230/bench/w64/stats.py /data/qe-wt/mig230/bench/w64/results/ab_demo1_*.json --metric per_stream_tok_s --scenario edit --conc 1 --baseline off --json /data/qe-wt/mig230/bench/w64/results/ab_demo1_stats.json


Если план устраивает — та же команда без `--dry-run`. После прогонов `abrun.sh`
сам вызывает `stats.py` с `--metric per_stream_tok_s --scenario <первый из
--scenarios> --conc <первый из --conc> --baseline <первый арм>` и пишет
`ab_<run>_stats.json`; остальные срезы добираются вызовом `stats.py` (готовая
команда печатается в конце).

### 4.3 Что появляется в `results/`

* `ab_<run>_<arm>_r<k>.json` — результат прогона (при `--reps 1` —
  `ab_<run>_<arm>.json`). Это JSON `ab.py` плюс поля `arm`, `run_id`, `repeat` и
  `plan` (раунд, номер в порядке, порт, каталог корпуса, image, scenarios, conc,
  reqs, max_tokens, warm, temperature, args, base_env, arm_env).
* `ab_<run>_<arm>_r<k>.log` — stdout/stderr прогона и точная команда (в `%q`).
* `ab_<run>_stats.json` — вывод `stats.py --json`; если он попал в glob
  (повторный разбор той же кампании), `stats.py` узнаёт свой вывод и пропускает
  его, а не падает с «not a result».

---

## 5. Как читать вывод

### 5.1 Один арм: mean и CI (это проверочный запуск из задачи)

    stats.py  metric=tasks_per_hour  unit=tasks/hour  alpha=0.050  version=1
    inputs: 3 run(s), 1 arm(s); per-arm CI: Student t for n<=30, normal for n>30; bootstrap: 10000 resamples, seed=1234
    
    per-arm (a sample is one run = one JSON; request-level values are not independent):
    arm       n           mean        stdev           se  95% CI                             min          max
    e1_off    3        1803.05       101.27        58.47  [1551.47, 2054.62]             1737.95      1919.73
    ci: e1_off t(df=2)
    
    samples (one sample = one run):
      e1_off
        bench/w64/results/e1_off_s11.json                               1919.73
        bench/w64/results/e1_off_s12.json                               1737.95
        bench/w64/results/e1_off_s13.json                               1751.46
    
    configs (recorded in the JSONs; a comparison needs these to match):
      e1_off  schema=agentload model=qwen4-35b-a3b-qengine scenarios=exact-answer,json-schema,edit,arithmetic,multiturn reqs=100 tokens=200 conc=4 warm=2 temperature=0.2 turns=3 tool_wait=1.0 token_len=6000 thinking=default retries=1 timeout=300.0 task_timeout=600.0
    
    no comparison: one arm. Give the runs of a second arm, or use --baseline with >=2 arms.

Поля: `n` — число прогонов (3); `mean` — среднее; `stdev` — выборочное σ (ddof=1);
`se = stdev/sqrt(n)`; `95 % CI` — интервал среднего (t для n ≤ 30, нормальное для
n > 30, метод печатается строкой `ci:`); `min/max` — крайние прогоны (по ним видно
выбросы); `samples` — сами значения. `configs` — то, что записано в JSON; поля,
которых там нет, честно печатаются как `not recorded` и не угадываются.

### 5.2 Два арма: пограничный случай и предупреждение о прогонах

Реальный пример (арм off против арма w16 из той же серии e1):

    stats.py: WARN bench/w64/results/e1_w16_s12.json: solved 0 of 100 tasks - this is a gate failure (warmup_zero), not a slow run; its value is not a measurement
    stats.py: WARN bench/w64/results/e1_w16_s13.json: solved 0 of 100 tasks - this is a gate failure (warmup_zero), not a slow run; its value is not a measurement
    stats.py  metric=tasks_per_hour  unit=tasks/hour  alpha=0.050  version=1
    inputs: 6 run(s), 2 arm(s); per-arm CI: Student t for n<=30, normal for n>30; bootstrap: 10000 resamples, seed=1234
    
    per-arm (a sample is one run = one JSON; request-level values are not independent):
    arm       n           mean        stdev           se  95% CI                             min          max
    e1_off    3        1803.05       101.27        58.47  [1551.47, 2054.62]             1737.95      1919.73
    e1_w16    3         573.48       993.30       573.48  [-1894.02, 3040.98]               0.00      1720.45
    ci: e1_off t(df=2); e1_w16 t(df=2)
    
    configs (recorded in the JSONs; a comparison needs these to match):
      e1_off  schema=agentload model=qwen4-35b-a3b-qengine scenarios=exact-answer,json-schema,edit,arithmetic,multiturn reqs=100 tokens=200 conc=4 warm=2 temperature=0.2 turns=3 tool_wait=1.0 token_len=6000 thinking=default retries=1 timeout=300.0 task_timeout=600.0
      e1_w16  schema=agentload model=qwen4-35b-a3b-qengine scenarios=exact-answer,json-schema,edit,arithmetic,multiturn reqs=100 tokens=200 conc=4 warm=2 temperature=0.2 turns=3 tool_wait=1.0 token_len=6000 thinking=default retries=1 timeout=300.0 task_timeout=600.0
    
    comparison: e1_off (baseline) vs e1_w16
      n            3 vs 3
      mean         1803.05 vs 573.48   (tasks/hour)
      95% CI       [1551.47, 2054.62] vs [-1894.02, 3040.98]
      config       MATCH
      difference   -1229.56  (-68.19%)   (arm - baseline)
      Welch t      t=-2.133, df=2.04, p=0.1640
      t-CI        95% of diff: [-3662.08, 1202.95]  (t(df=2.04))
      bootstrap   95% CI of diff: [-1863.64, -87.10]  (10000 resamples, seed='1234|tasks_per_hour|e1_off|e1_w16')
      verdict      BORDERLINE - the bootstrap CI excludes 0 but Welch p=0.1640 >= alpha=0.0500; do not call it

Здесь видно сразу две вещи:

* у `e1_w16` два прогона из трёх — **gate failure**: `solved 0 of 100`. `stats.py`
  предупреждает об этом в stderr (строки `WARN ... gate failure (warmup_zero)`) и
  всё равно считает mean — но такой арм нельзя сравнивать, его надо перезапустить;
* вердикт `BORDERLINE`: bootstrap-CI разницы не содержит нуля, а Welch `p = 0.164` —
  нет. Правило требует обоих условий, поэтому разница **не называется**. Это ровно
  тот случай, когда «−68 %» выглядит как результат, а на деле это два нулевых
  прогона и один живой.

### 5.3 Чистый `DIFFERENT` (учебные числа, не результат стенда)

    comparison: a (baseline) vs b
      n            3 vs 3
      mean         705.0 vs 765.0   (tok/s)
      95% CI       [692.6, 717.4] vs [752.6, 777.4]
      config       MATCH
      treatment    env declared per arm (the treatment; base env matched):
        arm_env      arm only: FLASH_BLK_LMAX=16, FLASH_PP_LOOKUP=1
      difference   +60.0  (+8.51%)   (arm - baseline)
      Welch t      t=14.697, df=4.00, p=0.0001
      t-CI         95% of diff: [48.7, 71.3]  (t(df=4.00))
      bootstrap    95% CI of diff: [53.3, 66.7]  (10000 resamples, seed='1234|per_stream_tok_s|a|b')
      verdict      DIFFERENT - the bootstrap CI excludes 0 and Welch p<0.0500

### 5.4 Поля сравнения и вердикты

* `difference` — `mean(arm) − mean(baseline)` и то же в % от baseline.
* `Welch t` — t, df Уэлча и двусторонний `p` (не предполагает равных дисперсий).
* `t-CI` — t-интервал разницы (df Уэлча; нормальное приближение при df > 30).
* `bootstrap` — перцентильный bootstrap-CI разницы: 10000 ресэмплов **с возвратом
  внутри каждого арма**, сид печатается (строка `seed=...`), поэтому повторный
  запуск даёт те же числа. Это и есть «CI разницы» из правила.
* `config` — `MATCH` / `MISMATCH` с перечислением различий; `not recorded` —
  поля, которых нет хотя бы с одной стороны; `treatment` — env, объявленный
  лечением (`plan.arm_env`).
* Вердикты:
  * `DIFFERENT` — bootstrap-CI не содержит нуля, Welch `p < alpha`, конфиги
    совпали. Только это можно цитировать.
  * `BORDERLINE` — CI и p разошлись (одно говорит «есть», другое «нет»).
    Не результат; нужно больше прогонов.
  * `NO DIFFERENCE` — CI разницы содержит ноль.
  * `REFUSED` — сравнение отклонено: конфиги разные (код 3) или `n < 2` (код 4).
  * `FORCED: ...` — сравнение после `--force` при разных конфигах; не цитировать.

---

## 6. Правило вердикта

> **Never call a difference unless its CI excludes zero AND the configs match.**
>
> Разницу нельзя называть, пока её 95 % CI не исключает ноль И конфиги не совпадают.

Реализация в `stats.py` (строже, чем формулировка, и это сделано намеренно):
`DIFFERENT` требует **трёх** условий — bootstrap-CI разницы не содержит нуля,
Welch `p < alpha` и конфиги совпали. Если CI и p расходятся — `BORDERLINE`, не
вердикт. Если конфиги разные — `REFUSED` (или `FORCED` после `--force`, что
запрещено цитировать). `n < 2` — всегда отказ.

Практические следствия:

* Метрику решения выбирайте **до** кампании. Пять метрик по 5 % дают примерно 23 %
  шанс хотя бы одного ложного `DIFFERENT`; если метрик несколько, делите `alpha`
  на их число (Bonferroni) или требуйте совпадения знака на второй кампании с
  другим сидом.
* Вторая кампания с другим `--seed` (например 5678) — правильная проверка
  устойчивости: план другой, шум другой, знак разницы должен совпасть.
* «Разница была значимой в прошлый раз» не заменяет CI: у CI есть ширина, и она
  зависит от n.

---

## 7. Чего это не исправляет

* **Систематический прогрев.** Свежий корпус на прогон, `--warm` как в армах
  стенда, никакого `--warm 0` в A/B (BENCH-AGENTLOAD §5.1). Рандомизация не делает
  прогрев случайным — она лишь не даёт ему совпасть с армом.
* **Дрейф остаётся в дисперсии.** CI станет только шире; рандомизация убирает
  смещение, а не шум.
* **Bootstrap на n = 3 грубый.** Перцентильный bootstrap по трём точкам — это
  санитарная полоса, а не точный интервал; для вердиктов лучше n ≥ 5.
* **p95 TTCS при малом числе решённых.** Правило BENCH-AGENTLOAD §3.6 (≥100
  решённых на прогон для p95) остаётся в силе; `stats.py` не увеличивает выборку
  внутри прогона.
* **Доверие к записанному конфигу.** Если JSON врёт про `image/env`, защита не
  сработает: `ab.py` пишет то, что ему передали. `abrun.sh` фиксирует image и
  базовый env на всю кампанию, поэтому для A/B используйте его.
* **«Армы отличаются только лечением»** — это ответственность постановки. Базовый
  env кладите в `--env`, лечение — после `name|`. Для старых JSON без `plan`
  (нет разделения base/arm env) `stats.py` сравнивает **весь** env строго — если
  различие env и есть лечение, нужен `--force` (и вердикт будет `FORCED`), либо
  перезапуск через `abrun.sh`.
* **Один прогон = один запуск контейнера.** Время старта и прогрева в измеряемые
  группы не входит, но разброс старта остаётся в шуме; поэтому R повторов, а не
  «побольше запросов за один раз».
* **Статистика не заменяет дизайн.** Если сравнивать разные image, разные
  fixtures или разные лимиты токенов, `stats.py` откажется (код 3) — это фича.

---

## 8. Указатель

| файл | зачем |
|---|---|
| `bench/w64/ab.py` | один арм: контейнер, фикстуры, группы tok/s (не менялся) |
| `bench/w64/abrun.sh` | R повторов в рандомизированном полноблочном порядке, потом `stats.py` |
| `bench/w64/stats.py` | n/mean/stdev/SE/95 % CI, Welch t-test, bootstrap-CI разницы, защита конфигов |
| `docs/BENCH-AGENTLOAD.md` | goodput-харнесс, протокол A/B и минимальные размеры выборки |
| `bench/w64/README.md` | механика `ab.py`, env, корпус, порты |
| `docs/RESULTS.md` | снимок данных стенда (откуда числа §2) |



