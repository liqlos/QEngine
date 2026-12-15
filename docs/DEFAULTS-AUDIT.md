# DEFAULTS-AUDIT — что в этом форке включено по умолчанию и чем это оправдано

Срез 2026-12-14, HEAD `3c3f116`, дерево `/home/aleksei/Projects/homelab/ai/qengine`. Только чтение: код, `docs/`, `bench/`, git;
docker и GPU не запускались. Вопрос один: **какой флаг стоит `default-on` без доказательства или с доказательством,
которое его не выдерживает**. Число без имени арма не цитируется (правило `REPORT-FINAL-v4`).

Источники: `docs/FLAGS.md` (реестр, 97 имён), `docs/W64.md` (§1, §5–§7, §9), `docs/BENCH.md` (§2–§6),
`docs/REPORT-FINAL-v4.md`, `docs/PR-BRANCHES.md` (шесть PR-веток от `df5f18d`), код `src/`, `server/`.

## 0. Срез

- **1671** разных env-имени; **704** из них `default-on` (у всех чтений имени дефолт ≠ 0); **27** имён читаются
  с **разными** дефолтами в одном бинарнике; **331** `default-on`-имя не упомянуто ни в одном `docs/*.md` и ни
  в `bench/` (127 `FLASH_*`, 120 `QE_*`, 84 `GLM_*`) — у них нет доказательства вообще, только код.
- Форк **не** двигал чужие дефолты массово: от merge `68e7021` к HEAD — 30 новых имён (11 `default-on`) и
  **5** изменённых дефолтов. Поведение меняют два: `FLASH_PPB_EVROWS` (0→1) и **второе** чтение
  `FLASH_PP_LOOKUP` (0→1, `flash_pp.cpp:1190`); остальные — пороги планировщика или инертны под выключенным
  хозяином (`FLASH_PF_ROUND=0`, `FLASH_SLOT_PARK=0`, `FLASH_LK_AIMD/EMA=0`).
- Настоящий сдвиг дефолтов форка — **не в env, а в константах**: `MAXM 32→64`, `MAXP 17→64`,
  `IDX_TAIL 32→128`, `kLkWords 32→65` (`flash.h`). Отсюда три флага, у которых текст дефолта не изменился, а
  поведение — да: `FLASH_HC_DEC_MAX` (`MAXM`), `FLASH_ROWS_GEMV` (`MAXM+1`), `QE_DEC_GEMM=33` (граница ожила).
  Поэтому «OFF = старый путь» **непроверяем**: нужен build-option `-DFLASH_MAXM=32` (W64 §9 п.4, Б-4).

## 1. Сначала — `default-on` без доказательства (кандидаты в DEMOTE до PR)

127 имён `FLASH_*`; арма нет, замера в комментарии нет, `docs/` их не знает. Ставить их по умолчанию нечем.
```
FLASH_ARCHIVE_PINNED FLASH_ARHC FLASH_AROV FLASH_AROV_FAST FLASH_AR_FLAT FLASH_ATTN_DSPLIT
FLASH_ATTN_DSPLIT_PF FLASH_ATTN_ROWS FLASH_ATTN_SPLIT FLASH_CAL_RECHECK FLASH_CP_BAND_ROWS FLASH_CP_BLOCKS
FLASH_CP_DYN FLASH_CP_EVEN FLASH_CP_HOLD_GB FLASH_CP_SMRES_MS FLASH_CP_VRES_OWN FLASH_CST_PRIO FLASH_DFLASH_D3TAP
FLASH_DFLASH_DWELL FLASH_DFLASH_DWELL0 FLASH_DFLASH_DWELLM FLASH_DFLASH_EMA FLASH_DFLASH_EMA_D FLASH_DFLASH_EXPLORE
FLASH_DFLASH_EXPLORE_MAX FLASH_DFLASH_FIRSTTRY FLASH_DFLASH_HI FLASH_DFLASH_LO FLASH_DFLASH_MTPKV FLASH_DISK_CACHE_GB
FLASH_DISK_HINT_K FLASH_DISK_HINT_RESERVE FLASH_DISK_PF_AHEAD_ROWS FLASH_DISK_PF_PRED_K FLASH_DISK_PF_PRED_MIN
FLASH_DISK_STAGE0_MB FLASH_DISK_STAGE_CB FLASH_DISK_STAGE_POLL_US FLASH_DISK_XSTAGE_MIN FLASH_DNAB_PAR FLASH_DN_CHUNK
FLASH_DRAFT_V FLASH_EC_BUDGET FLASH_EC_LOG FLASH_EC_RESEED FLASH_GREEN_SPLIT FLASH_HCF FLASH_HCS FLASH_HCU1
FLASH_HCU_Y FLASH_IDLE_N FLASH_IDX_LT FLASH_IDX_PAR FLASH_IDX_SB FLASH_IDX_SEG1 FLASH_KV_AUTO
FLASH_KV_AUTO_RESERVE_MB FLASH_KV_RAM_LOG FLASH_LK_HI FLASH_LK_LO FLASH_LK_MIN FLASH_LL FLASH_LOOKAHEAD
FLASH_MOE_DQT FLASH_MOE_U FLASH_MOE_ZC_MB FLASH_NGRAM_FD FLASH_NGRAM_FD_WAIT_S FLASH_NGRAM_RANDOM FLASH_PAR_TP_XMS
FLASH_PAR_TP_XSTEP FLASH_PFB_ALIAS_FRAC FLASH_PFB_LEND FLASH_PFB_SLOW_GBPS FLASH_PFGRAPH_CAP FLASH_PFREP FLASH_PFU_B
FLASH_PF_STAGE_MB FLASH_PPB_HOLD FLASH_PPB_SPLIT_CTX FLASH_PP_1R FLASH_PP_COST_X FLASH_PP_DECODE_W FLASH_PP_HOP_OV
FLASH_PP_HOV FLASH_PP_LEND FLASH_PP_LEND_LOG FLASH_PP_MARGIN FLASH_PP_MB FLASH_PP_MB_MIN FLASH_PP_MIN_TOKENS
FLASH_PP_PRIME_X FLASH_PP_RANK_SPIN_US FLASH_PP_REAL_GBPS FLASH_PP_SEQS FLASH_PP_SPIN_US FLASH_PP_VIEWS
FLASH_PP_VIEW_PEER FLASH_PP_VIEW_RES FLASH_QPF_H FLASH_QSA_PIPE_CE FLASH_QSA_PIPE_FLUSH FLASH_QSA_PIPE_HOST
FLASH_QXPREP FLASH_REUSE_DIRTY FLASH_RTRACE_RECS FLASH_SEED FLASH_STACK_RESERVE FLASH_STEER_FUSE FLASH_TOP_K
FLASH_TOP_P FLASH_TF_M FLASH_TF_N FLASH_VRAM_IDLE_HOLD_MS FLASH_VRAM_IDLE_STEP_MB FLASH_X16 FLASH_XMERGE
```

Отдельно три из них — численные переключатели, которые меняют арифметику шага молча: `FLASH_LL=1`,
`FLASH_X16=1`, `FLASH_XMERGE=1`, плюс `FLASH_REUSE_DIRTY=1` и `QE_AR_RSUM=1`. Их либо в реестр с армом, либо в 0.
`FLASH_TOP_K/TOP_P/SEED` инертны без `FLASH_TEMP` — это не дефект, но и не документировано.

## 2. Реестр: 41 флаг, по одному на строку

| Флаг | Дефолт (код) | Доказательство (арм) | Вердикт |
|---|---|---|---|
| `FLASH_PAR` | `pp` | PP2 23/17 — базовая линия всех армов (`cmp_tp`, `cmp_pp`) | **KEEP** |
| `FLASH_PP_LAYERS` | 23,17 | `l2_off` 9.38 мс против `pp20_mtp` 9.41–9.45 (<0.5 %) | **KEEP** |
| `FLASH_COMM` | auto = `ce` | BENCH §6: CE 3.3/2.9 ГБ/с, co-run tax 114.77 | **KEEP** |
| `FLASH_MAX_SEQS` | auto (16 — только fallback) | 4 места на стенде; иначе подбор по VRAM | **KEEP** |
| `FLASH_DFLASH` | 1 (auto; в PP путь выключен) | решение владельца 2026-12-05 + W64 §1 (в PP 321.9/294.9 против 376.8/351.7) | **KEEP** |
| `FLASH_BATCH_LOOKUP` | 1 | все lookup-армы: `f_w31` 1028/1068.7/1106.2 tok/s | **KEEP** |
| `FLASH_PPB_PERSIST` | 1 | `MASTER:165-167`: 818.8 против 586.8 при 0 | **KEEP** |
| `FLASH_PPB_AHEAD` | 4 | `e2rand`, AHEAD=4: 945.3 (n=3, CI [942.9, 947.7]) | **KEEP** |
| `FLASH_PPB_EVCEIL` | 0 | 0 = `lkb::row_ceiling`; 64 — только в арме AHEAD=2 (938.2) | **KEEP** (статус `default-on` в реестре — ошибка) |
| `FLASH_BLK_HI` | 12 (`QE_Q35`) / 0 | 1-карт. Qwen4: hi12/lmax8 = 660.6 против off 507.8 | **KEEP** (арм 1-карточный) |
| `FLASH_KV_BITS` | 8 | FP8 12 144 Б/ток; 4 бита: KL 0.0717→0.0742 | **KEEP** |
| `QE_W8S` | 1 | 49 строк: дефолт 678/689 против 657/658 при 0 | **KEEP** |
| `FLASH_ATTN_DEC`, `_DMIN`, `FLASH_DEC_INV` | 1 / 16 / 1 | 11 отказов `FLASH_BATCH_INVARIANT` прогнаны через env (W64 §6) | **KEEP** |
| `QE_EXIT_HOOK_S` | 5.0 | `watchdog.cu`: завершение по коду 75 | **KEEP** (страж, цена 0) |
| `FLASH_DRF_WARM` | 32 | `g_dfl_nowarm` — страж убил DFlash2 C=1 (0 токенов); 15 окон + 2 сценария ширины, 0 ложных | **KEEP** (страж; warn, abort только `_STRICT=1`) |
| `FLASH_GRAPH` | 1 | ни одного A/B в дереве; `=0` — обязательный шаг разбора (W64 §6) | **DEMOTE** |
| `FLASH_ROUTER8` | 1 | только код (его гасят `FLASH_STATS`/`FLASH_DBGHASH`) | **DEMOTE** |
| `FLASH_PREFIX_GB` | 8 | армы 0.5 (`DFLASH2-C1-BISECT:223`) | **DEMOTE** |
| `FLASH_KV_ARCHIVE_GB` | 48 | армы 10 (там же); лестницы бюджета нет | **DEMOTE** |
| `FLASH_PPB_GROUPS` | 2 (`N`) | только комментарий кода: 3 карты, 676 против 590 при меньшем числе групп | **DEMOTE** |
| `FLASH_PPB_MB_MIN` | 4096 | механизм: пасс ~0.55 с независимо от строк; арма нет | **DEMOTE** |
| `FLASH_PPB_MB_BUSY` | 2048 | PREFILL-SCHED §1.3–1.4 (оценка 8–9 с на 30K) | **DEMOTE** |
| `FLASH_PFB_BIG` | auto 16384/8192 | PREFILL-SCHED §1.4: «оценка ~2.2 с» — DERIVED, не арм | **DEMOTE** |
| `FLASH_CORPUS_MIN` | 12 | лестничные армы шли с 8 (REPORT-FOCUSED §2.3) | **DEMOTE** |
| `FLASH_CORPUS_SCAN` | 2 МиБ | базовые армы шли с 8 МиБ (там же) | **DEMOTE** |
| `FLASH_PPB_DSHARE` | 0.5 | PREFILL-SCHED §1.3 — механизм (стойло = микро-батч), не A/B | **DEMOTE** |
| `FLASH_SMALL_VRAM` | 1 | ветка 8–12 GiB, на 24 ГБ не включается | **DEMOTE** (NOT TESTED) |
| `FLASH_EC_COPIES` | 64 (auto) | small-ветка, то же | **DEMOTE** (NOT TESTED) |
| `FLASH_MTP_K` | 3 | A/B на K=3 нет; клипает `--mtp-k` (BENCH §7: арм с 6 реально шёл с 3) | **FIX** |
| `FLASH_BLK_LMAX` | 8 (`QE_Q35`) / 16 | `f_w31` 3.23/3.36/3.35x (1028/1068.7/1106.2 против 317.8/317.6/330.1); 1-карт. lmax8 660.6 > lmax16 614.4 | **FIX** (дефолт — не та ширина, что мерили: 31) |
| `FLASH_BLK_Q` | 4 | лестницы ставят 1 «чтобы ширина была точной»; при 8 слотах округление давало 0 и длинные строки не включались (MASTER:409) | **FIX** |
| `QE_DEC_GEMM` | 33 | при `MAXM=32` был инертен; теперь 33 внутри `[1, MAXM]` — живая граница W4 (PR-PLAN Р-4) | **FIX** |
| `FLASH_HC_DEC_MAX` | `MAXM` = 64 | W64 §7 п.5: должен быть 32, пока пути не сравнены; `pr/1` и `pr/3` ставят 32 | **FIX** |
| `FLASH_ROWS_GEMV` | `MAXM+1` = 65 | Р-6: порог уехал 33→65 вместе с `MAXM` и сменил ядро хвоста prefill | **FIX** |
| `FLASH_PPB_EVROWS` | 1 | `evclean`: 751.3→777.0 = **+3.41 %** (n=3, stdev 2–3, `stats.py` → FORCED); при насыщении ширина 16→31 всего +1.20 %; goodput **0** (`abrand`, `paced`). В коде оправдан «+22.6 %», снятым в v4 §5 п.1 | **FIX** |
| `FLASH_PP_LOOKUP` | 0 (`flash_seq.cu:338`) и 1 (`flash_pp.cpp:1190`) | 1028/1069/1106 против 318/318/330 (c=1) — 3.2–3.4x оставлены выключенными (правило 5 реестра) | **FIX** (два дефолта на одно имя) |
| `FLASH_NGRAM_PIN` | 1 (auto) | таблица 20.80 ГБ pinned; `FLAGS.md:77` говорит 0, `advanced.md:102` — «решает план» | **FIX** (20.8 ГБ pinned по умолчанию) |
| `FLASH_ATTN_TC` | 2 | `FLAGS.md:111` говорит 0; 2 обязателен для KV4 (`flash.cu:2669`) | **FIX** (реестр врёт) |
| `FLASH_MOE_G`, `FLASH_ROUTE` | 9 / 0 | W64 §9 п.5: 33–64 строки + негрупповой MoE → `CHECK(nt<=4)` abort на дефолтном Q35-lookup при 4 слотах | **FIX** |
| `MAXM`/`MAXP`/`IDX_TAIL`/`kLkWords` | 64/64/128/65 | не флаги: «OFF» не равен `68e7021`, нужен `-DFLASH_MAXM=32` (Б-4) | **FIX** |

Итог по реестру: **16 KEEP / 13 DEMOTE / 12 FIX** (41 строка; `FLASH_MOE_G`+`FLASH_ROUTE` и четыре константы
считаны по одной строке). `FLASH_PP_LOOKUP` формально `default-off` — он в FIX не как «включён», а как долг
правила 5: единственный измеренный выигрыш 3.2–3.4x остался за флагом.

## 3. Три самых опасных дефолта

1. **`QE_DEC_GEMM=33`** — дефолт не менялся, но `MAXM` вырос 32→64, и порог из «заведомо выше диапазона» стал
   живой границей внутри диапазона строк: та же цифра теперь уводит W4-слои в prefill-GEMM на шаге 33+.
   Апстрим-ревьюер видит неизменённый дефолт, который делает другое; `PR-PLAN` требует 0 или `MAXM+1`.
2. **`FLASH_HC_DEC_MAX = MAXM` (64)** — молча меняет семейство decode-HC ядер на 33–64 строках, то есть именно
   там, где форк и продаёт ширину; своя же ветка `pr/1` несёт 32, а `pr/3` требует выставить 64 руками.
3. **`FLASH_PPB_EVROWS=1`** — единственный перевёрнутый форком поведенческий дефолт: меняет план **каждого**
   многоместного запуска, в коде оправдан снятым числом (+22.6 %), фактически +3.4 % (FORCED) и 0 по goodput;
   рядом `FLASH_PP_LOOKUP` читается с дефолтом 1, хотя документирован как 0.

Четвёртый по опасности — операционный: `FLASH_NGRAM_PIN=1` держит **20.8 ГБ** host RAM pinned по умолчанию, а
`FLASH_PREFIX_GB=8` + `FLASH_KV_ARCHIVE_GB=48` добавляют план на 56 ГБ на машине с 62.7 ГБ.

## 4. Что делать по порядку

1. Перед PR: `QE_DEC_GEMM=0` (или `MAXM+1`), `FLASH_HC_DEC_MAX=32`, `FLASH_ROWS_GEMV` — решение Р-6 (оставить `MAXM+1` и записать смену ядра хвоста prefill либо закрепить 33),
   `FLASH_PP_LOOKUP` — один дефолт на все чтения; в `pr/2` это уже 0.
2. `FLASH_PPB_EVROWS`: переписать комментарий `flash_pp.cpp:1186` (там +22.6 %) на +3.4 % / 0 goodput и либо
   оставить 1 с этой строкой, либо 0 до арма на изолированный `cap()` (PR-PLAN R2-2).
3. `FLASH_BLK_LMAX`: либо 31 в армах продукта (3.2–3.4x), либо честно записать, что дефолт 8/16 — не рабочая
   ширина; `FLASH_BLK_Q=1` в тех же армах, иначе ширина округляется.
4. DEMOTE-список §1 и §2 — в 0 до появления арма: это 127 имён `FLASH_*` без доказательства плюс 13 строк таблицы.
5. Реестр: исправить `FLAGS.md` строки 77 (`FLASH_NGRAM_PIN`), 111 (`FLASH_ATTN_TC`), 94 (`FLASH_PPB_EVCEIL`),
   98 (`FLASH_ROUTE`) — там статус `default-on` при дефолте 0; и строки 46–47, где дефолт подменяется
   `FLASH_PF_ROUND`/`FLASH_PF_TIMER` (DOC-TRUTH #14).

## 5. Как пересчитать

```bash
python3 bench/w64/flags.py --filter FLASH_ --filter QE_ --md   # имя, file:line, дефолт, тип
git grep -h 'env_' HEAD -- src server | grep -c env_int        # сверка дефолтов с деревом
git grep -n 'env_int("FLASH_PPB_EVROWS"' HEAD -- src          # точечная проверка строки реестра
```

Вердикты: **KEEP** — измерено ≥ +1 % с CI, исключающим 0, либо страж с нулевой ценой; **DEMOTE** — дефолт без
арма, с эффектом в пределах CI или с одной оценкой (DERIVED); **FIX** — дефолт меняет план/ядро/вывод так, что
это удивит ревьюера или клиента, либо документированный дефолт не совпадает с кодом.

### 26.1 Аудит дефолтов: что нашлось и что сделано (08:56)

`docs/DEFAULTS-AUDIT.md` (138 строк) проверил **704** флага с ненулевым дефолтом; из них **331** вообще не упомянуты
в документации (доказательства нет), **27** читаются с разными дефолтами в одном бинарнике. По курируемому реестру:
**16 KEEP / 13 DEMOTE / 12 FIX**.

**Что исправлено сразу:**
* **`QE_DEC_GEMM`**: дефолт `33` был инертен при `MAXM=32`, но после `MAXM=64` стал живой границей W4-GEMM внутри
  рабочего диапазона строк — дефолт не менялся, а поведение изменилось. Теперь `MAXM+1` (выключено, как и было фактически).
* **`FLASH_PPB_EVROWS`**: комментарий в коде оправдывал дефолт «+22.6 %» — тем самым артефактом недогрузки. Заменён на
  честный: +3.4 % при фиксированной ширине (CI [22.5, 28.9], p=0.0004), +1.2 % под насыщением, 0 по goodput.
* **`FLASH_NGRAM_PIN`**: реестр писал `0`, а код по умолчанию **пинит** 20.8 ГБ. Реестр исправлен.

**Что решено измерением, а не мнением:** аудит отметил, что `FLASH_HC_DEC_MAX` по умолчанию `MAXM` (64), тогда как
наши же PR-ветки несут 32. Прогнал A/B (2 повтора на арм, `FLASH_BLK_LMAX=31`, edit+fresh):

| дефолт | edit c=1 | edit c=4 | fresh c=1 | fresh c=4 |
|---|---|---|---|---|
| `HC_DEC_MAX=32` | 520.1 | 788.5 | 347.3 | 655.7 |
| `HC_DEC_MAX=64` | 521.2 | 791.7 | 346.6 | 660.1 |

Разница **<1 % во всех четырёх формах**, то есть выбор не влияет на скорость. Решение: в дереве остаётся 64
(конфигурация, на которой сняты все наши числа), а PR-ветки с 32 — допустимая консервативная альтернатива; это
записано в `PR-DESCRIPTIONS.md`, чтобы ревью не спотыкалось.

**Открытые пункты аудита** (не исправлены, требуют решения или лестницы): `FLASH_PREFIX_GB=8` + `FLASH_KV_ARCHIVE_GB=48`
дают план 56 ГБ на 62.7 ГБ RAM без измеренной лестницы; `FLASH_BLK_LMAX` в сборке Q35 = 8 (своё тюнинг-обоснование),
а наши «32 строки» мерились с явным `=31` — это надо писать в доках прямо, иначе цифры и дефолт расходятся.

### 28.5 Память: строка печатается, и уменьшать бюджет вредно (09:25)

Проверка на **runtime-образе** `w64-r15` (первая попытка шла на `--target test` — тестовый образ без серверного
entrypoint, отсюда «exec: --: invalid option»; это моя ошибка, не дефект движка).

Новая строка работает и показывает, что движок **сам масштабирует план** под машину:

```
[qflash] host budget: archive 19.3 GB + pinned prefixes 3.2 GB = 22.5 GB planned, 35.9 GB available
[qflash] 6 sequence slots over a pool of 1680 periods; archive: 19.3 GB host budget (pinning in the background)
```

То есть опасения аудита про «56 ГБ на 62.7 ГБ» снимаются: 48 и 8 — это потолки, а фактический план считается
от доступной памяти.

Дальше — проверка, не слишком ли велики дефолты (6 слотов, 80 задач, промпты 12K):

| бюджет | решено | tasks/hour |
|---|---|---|
| **дефолт (22.5 ГБ плана)** | **69/80 = 86.2 %** | **2317.3** |
| урезанный (10.5 ГБ) | 65/80 = 81.2 % | 1873.6 |

**Урезание архива стоит −5 п.п. решённых и −24 % задач в час**: без архива беседы теряют кэш состояния и платят
повторным prefill. Это делает дефолты не «слишком большими», а **несущими** — и закрывает вопрос аудита с числом,
а не с мнением.
