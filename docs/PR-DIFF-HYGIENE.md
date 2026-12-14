# Гигиена диффов: шесть PR-веток против df5f18d

База — `df5f18d` (QEngine 2.3.0). Ветки: `pr/1-wide-verify` … `pr/6-agentload`.
`pr/2`–`pr/4` стоят на коммите `69b4c7e` (= весь `pr/1`), поэтому их полный дифф повторяет находки pr/1;
в таблице это отдельная колонка, в разделах — только собственные находки ветки.

Метод: `git diff df5f18d..pr/<n>`, затем разбор добавленных строк (хвостовые пробелы, табы, длина строки,
перевод строки в конце файла, TODO/FIXME/XXX/#if 0, отладочные печати, закомментированный код, мёртвые
имена) и сверка каждого нового комментария с кодом и с деревом (`git grep`, `git ls-tree`).

Класс «файл не на месте» чист: во всех шести диффах только `src/`, `tests/`, `server/app.py`,
`bench/agentload.py`; ни docs/, ни артефактов сборки, ни редакторских файлов, ни бинарников.
Класс «пробелы» чист: 0 строк с хвостовыми пробелами, 0 табов, все новые файлы кончаются переводом строки;
строки >130 символов — норма базы (в `src/flash/flash.cu` на df5f18d их 512), поэтому длинные строки не считаю.

## Сводка

| ветка | коммит | файлов | находок | must-fix | из них наследует pr/1 |
|---|---|---|---|---|---|
| pr/1-wide-verify | 69b4c7e | 12 | 10 | 7 | — |
| pr/2-evrows-budget | d597291 | 3 | 4 | 2 | 10 (7) |
| pr/3-batch-invariant | e4c714b | 1 | 4 | 2 | 10 (7) |
| pr/4-drafter-guards | 53c0067 | 6 | 10 | 6 | 10 (7) |
| pr/5-prefill-timer | f30ddb8 | 3 | 4 | 1 | — |
| pr/6-agentload | 8f7db91 | 1 | 3 | 1 | — |
| всего своих | | | 35 | 19 | |

## pr/1-wide-verify (69b4c7e, +441/−98)

1. **must** `src/flash/step_budget.h:11` — «The engine includes this header from flash.h and keeps its own names (MAXM, kMaxStepOut) as aliases, so there is one definition». Неправда: заголовок включает только `tests/step_budget_unit.cpp:15`, а `MAXM` и `kMaxStepOut` объявлены отдельно в `src/flash/flash.h:151,153`. Правка: `#include "step_budget.h"` в flash.h и `constexpr int MAXM = flashstep::kRows, kMaxStepOut = flashstep::kStride;` — либо снять абзац.
2. **must** `tests/step_budget_unit.cpp:28`, `tests/yflush_unit.cpp:30` — тесты пинят копию константы (`kRows == 64 && kStride == 64`, локальный `MAXM = 64`): при смене MAXM они этого не заметят. Правка: оставить только связи (`kRows == kStride`, `kDrafts == kRows - 1`) и один `static_assert(MAXM == flashstep::kRows)` в flash.h.
3. **must** `src/flash/flash_ycond.h:1,31` — «the decode HC read's decision, in one place a CPU test can include»: `ycond::plan()`/`ycond::ceiling()` не вызывает никто (`git grep ycond::` = заголовок + тест), `Worker::hc_read` держит те же три булева у себя (`src/flash/flash.cu:6988,6999,7000`) и читает `FLASH_HC_DEC_MAX` без `ceiling()`. Правка: заменить условия hc_read на `ycond::plan(m, ycond::ceiling(env_int("FLASH_HC_DEC_MAX", 32), MAXM), ...)` — либо удалить заголовок и `tests/yflush_unit.cpp`.
4. **must** `src/flash/flash_ycond.h:7` — «MAXM and hc_dec_max are the same number by default». На этом же коммите `MAXM = 64` (flash.h:151), а умолчание `FLASH_HC_DEC_MAX = 32` (flash.cu:6987). Правка: «MAXM (64) and the default hc_dec_max (32) are not the same number: every 33..64-row read takes the mid path».
5. **must** `src/flash/flash.cu:8510` — сообщение CHECK обрезано: «…the fixed-point down-projection is an». Правка: дописать («…is an m <= 32 path: set FLASH_MOE_DN_FX=0 or keep m <= 32»).
6. **must** `src/flash/flash.h:119-120` — строка над `IDX_TAIL = 128` всё ещё «32 >= 4 + MAXP keeps every key a pooling reads», а скобка «(48 at 44 rows)» не сходится ни с MAXP=64 (4+64=68), ни со старым MAXP=17. Правка: «128 >= 4 + MAXP = 68 keeps every key a pooling reads»; скобку убрать.
7. **must** `src/flash/flash_kernels.cuh:5963` — «(ballot over the m <= 32 rows keeps the row order…)» противоречит патчу: цикл в этом же месте идёт проходами по 32 строки до m = 64. Правка: «(one lane per row, 32 rows a pass keeps the row order…)».
8. minor `src/flash/flash.cu:8419` — литерал `m <= 32` рядом с MAXM в той же функции; комментарий причину объясняет, но имени у числа нет. Правка: `kKsRows = 32` в flash.h либо `m <= MAXM / 2`.
9. minor `src/flash/flash_capi.cpp:8000` — новый CHECK на :7998 зовёт `kMaxStepOut`, а запись тремя строками ниже — литерал 64 (`out[i * 64 + t]`). Правка: `kMaxStepOut` в обоих местах.
10. minor `tests/step_budget_unit.cpp:10`, `tests/yflush_unit.cpp:2` — «ctest: add X to the foreach() list in CMakeLists.txt», хотя тот же коммит это уже сделал (CMakeLists.txt:183). Правка: строку убрать.

## pr/2-evrows-budget (d597291, +171/−4)

1. **must** `src/flash/flash_pp.cpp:1145-1152` — пять строк статистики армов и самоопровержение («the +22.6 % aggregate of the first run … is not claimed here») внутри горячего цикла; при этом блок на умолчаниях не работает: `evlk = FLASH_PP_LOOKUP` с умолчанием 0 (:1154), так что «On by default since the confirmed measurement» (:1150) вводит в заблуждение — измерение снято с `FLASH_PP_LOOKUP=1`. Правка: одна фраза + ссылка на `docs/benchmarks.md`, числа и арм (`FLASH_PP_LOOKUP=1, FLASH_PPB_EVROWS=1`) туда же.
2. **must** `src/flash/flash_pp.cpp:1170` — литерал `64 / std::max(1, b.ahead)` для страйда шага, хотя та же серия ввела `kMaxStepOut` (`src/flash/flash_capi.cpp:7998`). Правка: `kMaxStepOut / std::max(1, b.ahead)`.
3. minor `src/lk_budget.h:58-63` — модель «0.424 ms/row → 14 строк» и защита от INT_MAX («launch geometry is small; no overflow here») в заголовке: числа без ссылки на docs/benchmarks.md, защиты недостижимы. Правка: одна фраза + ссылка, INT_MAX-ветки убрать.
4. minor `src/flash/flash_pp.cpp:1186` — `lkb::alloc_rows` аллоцирует четыре `std::vector` на каждый шаг (`lk_budget.h:117,131,137`) в планировщике, где соседние буферы переиспользуются (`g.currows`). Правка: держать scratch в `PpEngine`/`BgSlot`.

## pr/3-batch-invariant (e4c714b, +55/−2)

1. **must** `src/flash/flash.cu:435` против :447-448 и :472-473 — «One switch for every row-count-dependent choice» и «What it pins: FLASH_HC_DEC_MAX >= MAXM», но код это не пиннит, а отказывает; с умолчанием 32 (:457, и flash.cu:6987) `FLASH_BATCH_INVARIANT=1` падает на старте с «set FLASH_HC_DEC_MAX=64». Правка: `hcm = std::max(env_int("FLASH_HC_DEC_MAX", 32), MAXM)` внутри режима (тогда «pins» верно), либо вынести условие в первую строку блока как обязательное.
2. **must** `src/flash/flash.cu:444-445` — «(the tree calls the two layouts bit-identical; pinning costs the 16-row case +0.5 %)»: «the tree» — не арм и не файл, у +0.5 % нет ссылки, тогда как соседний `kv1_dec` (:487) свои числа подписывает. Правка: «kv1_dec's two layouts agree bit-exactly (md5 arm, docs/benchmarks.md); pinning costs the 16-row case +0.5 %».
3. minor `src/flash/flash.cu:478-479` — дельта в баннере старта («-5.6 %% tok/s …, 993.8 -> 938.2»); в этом дереве такие числа живут в комментариях с именем арма, а не в логе. Правка: одна фраза, числа — в docs/benchmarks.md.
4. minor `src/flash/flash.cu:457` — второй набор умолчаний тех же флагов (`FLASH_MOE_G=9`, `FLASH_ROWS_GEMV=MAXM+1`, `FLASH_HC_DEC_MAX=32`), которые читают :500, `moe()` и `hc_read`; смена умолчания в одном месте рассинхронизирует проверку. Правка: один getter на флаг.

## pr/4-drafter-guards (53c0067, +320/−1)

1. **must** `src/flash/flash_guards.h:132` — `fg_width_check` не вызывается движком (только `tests/flash_guards_unit.cpp:114-115`), хотя «Why» (:9-11) объявляет его вторым гардом PR. Правка: вызвать из записи батч-дрейфтера в `flash_dfl.cuh`, где считается `kd = min(kv, C)`, или убрать гард и его тесты.
2. **must** `src/flash/flash_guards.h:105,111` — `fg_warm_reset`/`fg_warm_forget` тоже без вызова в движке (только тест :70,75), т.е. обещания «a new prompt on a slot … its window starts over» и «the drafter was dropped (Worker::dfl_drop) …» не выполняются. Правка: позвать в сбросе слота и в `dfl_drop`, либо удалить обе функции.
3. **must** `src/flash/flash_guards.h:3,14,19,31,78,120,124`, `tests/flash_guards_unit.cpp:2`, `src/flash/flash.cu:82` — девять ссылок на `docs/DEAD-ENDS.md` и `docs/GUARDS.md`; в дереве их нет (в docs/: advanced, api, benchmarks, convert, formats, hardware, models/, windows). Правка: убрать ссылки либо положить оба документа в этот же PR.
4. **must** `src/flash/flash_guards.h:16-21` — абзац «How» описывает несуществующее включение: «flash_dfl.cuh is included INSIDE namespace flash (flash.cu:83 .. 13293), so a declaration in this header would land in that namespace». Фактически заголовок включён в `flash.cu:82`, до `namespace flash {` (:84), а `flash_dfl.cuh` — на :13301. Следствие: `FgWarm`, `FgKey`, `FgStep` и восемь `fg_*` попадают в глобальное пространство имён — единственный такой заголовок в `src/flash/` (ср. `ycond` в pr/1, `lkb` в `lk_budget.h`). Правка: обернуть в `namespace flash { namespace fgw {` и переписать абзац под фактическое место включения.
5. **must** `src/flash/flash_guards.h:76-80,122-126` — `__FILE__`/`__LINE__` берутся из заголовка, поэтому «check failed … at %s:%d» всегда указывает на flash_guards.h, а не на упавший шаг; движковый CHECK (`src/common.h:44`) печатает место вызова. Правка: передавать файл/строку из вызова (макрос или `__builtin_FILE()`/`__builtin_LINE()`).
6. **must** `tests/flash_guards_unit.cpp:149-166` — блок не может упасть: `planned` и `kd` считаются одним и тем же выражением `std::min(kv, C)` (:150-151), `EXPECT(!guard)` — тавтология, колонка `fires` (:163) ни на что не влияет (:165-166 считают так же). Правка: `planned = kv` (вызов до 180f71c) против `kd = std::min(kv, C)` и проверка, что гард срабатывает ровно на широком плане.
7. minor `src/flash/flash_guards.h:72` — `getenv("FLASH_DRF_WARM_STRICT")` + `atoi`, хотя файл включает `../env.h` ради `env_int` и все прочие флаги движка идут через него. Правка: `env_int("FLASH_DRF_WARM_STRICT", 0) != 0`.
8. minor `src/flash/flash_guards.h:4,9` — ссылки «vLLM #71719, 2026-12-12» и «SGLang #34189, 2026-08-09» без URL; цифра «0.3 % on the second request» из дерева не проверяется. Правка: URL или без цифр.
9. minor `src/flash/flash.cu:82` — включение стоит между constructor-блоком и `namespace flash` и тянет `<map>/<mutex>/<functional>` в 13k-строчный CUDA-TU ради выключенного по умолчанию гарда; единственный вызов — `flash_batch.cuh:1136`. Правка: включить из `flash_batch.cuh`.
10. minor `src/flash/flash_batch.cuh:1134-1136` — подключён только MTP (`has_mtp_ && bnseg_ == 1`, поле drafter жёстко 0), хотя заголовок и тесты описывают два дрейфтера (0 mtp / 1 dflash2) и окно на (worker, slot, drafter); DFlash2-окно теста недостижимо. Правка: передавать настоящий id дрейфтера или сказать в комментарии, что подключён только MTP.

## pr/5-prefill-timer (f30ddb8, +75/−11)

1. **must** `server/app.py:1362-1364` — докстринг «t_tok is the time of its last token, written on every step that fed one»: `t_tok` — часы гарда no-progress (`no_progress`, app.py:2474-2480); при задокументированном выключателе `QE_NO_PROGRESS_STEPS=0` (:2475) он перезаписывается на каждом вызове, а при включённом гарде на шаге без токена не пишется вовсе. Правка: «t_tok is no_progress()'s clock (app.py:2472-2480); with QE_NO_PROGRESS_STEPS=0 it is the time of the last step».
2. minor `server/app.py:3132` — `PFM_ROWS = 512` вручную копирует `PFM` движка (`src/flash/flash.h:136`; :129/:134 делают его зависимым от `-DQE_PFM`), а комментарий указывает на flash.cu. Правка: ссылка на flash.h:136 и оговорка, что расхождение ломает лишь кратность слайса PFM.
3. minor `server/app.py:1358` — параметр `now=None` у `itl_due` не передаётся ни разу (единственный вызов :2906). Правка: убрать или использовать.
4. minor `server/app.py:1178,1375,1378` — `checks`/`due` инкрементируются на каждом слайсе, а читает их только выключенный по умолчанию `FLASH_PF_TIMER_LOG` (:1177,1379). Правка: инкременты под `if self.timer_log`.

## pr/6-agentload (8f7db91, +2002)

1. **must** `bench/agentload.py:1` — 2002 строк нового harness'а agent-goodput лежат рядом с существующим `goodput_agent` (`bench/serving_suite.py:23`, `bench/compare/driver.py:32`) без ссылки, без записи в `docs/benchmarks.md` и без блока в `bench/compare/run_all.sh`; читается как дубль. Разница есть (там request-level SLA-goodput, здесь closed-loop задачи с проверкой ответа) — её и надо назвать. Правка: абзац «чем отличается от goodput_agent» + ссылка из docs/benchmarks.md и блок в run_all.sh.
2. minor `bench/agentload.py:146` — `DEFAULT_URL = "http://127.0.0.1:18070"`: порта 18070 нет больше нигде в дереве (сервер — 8080, `server/app.py:5554`; бенчи — 8181/8182 в `bench/serving_suite.py:135`, `bench/vllm_cfg_best.sh:17`). Правка: 8181 или обязательный `--url`.
3. minor `bench/agentload.py:1` — единственная проверка файла — его `--self-test` (`bench/agentload.py:1506`), и её не запускает ничего: ни `bench/compare/run_all.sh`, ни workflows (`.github/workflows/` — только docker-release и windows-release). Правка: вызвать self-test из run_all.sh/CI либо сказать в докстринге, что он ручной.

## Худшее

- `pr/4`: второй гард PR (`fg_width_check`) и обе функции окна (`fg_warm_reset`, `fg_warm_forget`) не подключены к движку, а тест «the 180f71c contract» — тавтология; с девятью ссылками на несуществующие документы PR читается как отчёт, а не как код.
- Самое резкое одиночное: `src/flash/flash_ycond.h:7` в `pr/1` — «MAXM and hc_dec_max are the same number by default» при MAXM=64 и умолчании 32 на том же коммите.
- `pr/1` — единственная ветка, где два новых заголовка (`step_budget.h`, `flash_ycond.h`) и их тесты описывают инвариант, которого движок не соблюдает; в `pr/2`–`pr/4` это наследуется целиком.
- `pr/5` и `pr/6` — самые чистые: по одному must-fix, оба про формулировки, а не про логику.
