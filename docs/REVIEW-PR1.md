# REVIEW-PR1 — адверсариальное ревью `pr/1-wide-verify` (69b4c7e, база df5f18d)

Читалось: полный диф ветки (1030 строк), деревья файлов через `git show`, `server/qe_capi.h`,
`server/engine.py`, `tests/test_batch.py`, оба новых CPU-теста (собраны `g++ -std=c++20 -I src`,
оба зелёные). Дерево `/home/aleksei/Projects/homelab/ai/qengine` стоит на другой ветке (`feat/w64-pp`), поэтому всё
читалось из `pr/1-wide-verify` (`git archive`). CUDA-сборка и GPU не запускались.

Итог: **1 BLOCKER, 4 RISK, 5 NOTE**. Не одобряю: основной сценарий ветки (широкий verify
33..64 строк) на дефолтной конфигурации сервера молча выдаёт неверные токены.

## BLOCKER

### B1. `k_moe_gu_g` считает не больше 32 строк на job — строки 32..63 теряют весь MoE
`src/flash/flash_kernels.cuh:6800`: `constexpr int NT = 4;` (комментарий 6791-6795: "in 8-row
tiles (up to 4 ...)"). Ядро грузит `xr[j]` и пишет `acth` только для слотов `0..8*NT-1`:
6820-6826, 6923-6928 (`if (j < nt)`), эпилог 6946-6954 (`n0 = 8*j + 2*t4 <= 31`).
Списки строк при этом уже до 64: `k_jobs`/`k_jobs_p` кладут в `jrow[job]` до m строк
(двухпроходный ballot, 5992-6007 и 6088-6103), а job shared-эксперта несёт **все** m строк.
`k_moe_dn_g` читает `acth[job][0..cnt-1]` (цикл 7061-7068), поэтому строки >= 32 получают
нулевой вклад всего MoE-подуровня: слоты 32..63 `acth_` не пишет ни один job, memset-а нет
(`flash.cu:3533`). Ни CHECK, ни non-finite guard не срабатывают — просто неверные логиты.

Достижимо по дефолту: `kb = min(e->k, MAXM/gmax - 1, kcap)` считается от `MAXM = 64`
(`flash_capi.cpp:8272`, `kcap = 64` в 8261), `e->k = min(k, e->kmax, MAXP-1)`, `e->kmax`
по умолчанию 3 (`flash_capi.cpp:4686`), слотов по умолчанию 16 (`flash.h:211`). 9+
одновременных последовательностей при k=3 дают 36..64 строки, 16 слотов — ровно 64: MoE
отсутствует у половины батча. До ветки тот же расчёт давал `32/16-1 = 1`, т.е. 32 строки, —
значит тезис коммита "the default path is unchanged: the wide plan is opt-in through
FLASH_BLK_LMAX" неверен: широкий шаг стал дефолтом многопоточного сервера. Тот же диапазон
дают PP-план `lkb::seg_rows(b.rows, b.rem, bk_, MAXP)` (`flash_pp.cpp:1140`) и `FLASH_BLK_LMAX`.

Почему не поймали: единственный дифференциальный тест этого пути — `tests/test_batch.py`
(batch против alone, bit-exact, строки 67-74) — имеет дефолт `NS=2` (`:12`); при `NS>=9` он
обязан упасть. Новые CPU-тесты широкий путь не исполняют вообще.

Минимальный фикс: `constexpr int NT = 8;` в `k_moe_gu_g` (static shared `red[4][NT][32][4]` =
16 KiB < 48 KiB, регистров при `__launch_bounds__(128)` хватает), либо прогон списка строк
чанками по 32 в том же теле; плюс `CHECK(cnt <= 8 * NT, ...)` как страховка.

## RISK

### R1. `FLASH_HC_DEC_MAX` не клампится; написанный и протестированный `ycond::ceiling` не подключён
`flash.cu:6987` (`static const int hc_dec_max = env_int("FLASH_HC_DEC_MAX", 32)`), 6988, 6999,
7000. `flash_ycond.h:19-21` документирует кламп ("a value above MAXM is a misconfiguration that
would make a large prefill read take the decode kernel"), `tests/yflush_unit.cpp:34` его
проверяет, но движок `flash_ycond.h` не включает и `ceiling` не зовёт (grep: только заголовок и
тест). `hc_read` зовут и на prefill (`flash.cu:10566`, `10582`, `10688`; m до PFM): при
`FLASH_HC_DEC_MAX >= 65` `hcs == true`, prefill уходит в split decode-ветку, где `NT_LAUNCH`
покрывает максимум 8 тайлов = 64 строки, т.е. строки выше 64-й не считаются (тот же 33-row баг,
только на prefill), а `mid` там false — staged mid не запускается.
Фикс: `#include "flash_ycond.h"`, `const int hc_dec_max = ycond::ceiling(env_int(...), MAXM);`
и заменить инлайн-условия на `ycond::plan(...)`.

### R2. Обе защиты широкого MoE — `CHECK`, т.е. abort процесса, а не отказ шага
`flash.cu:8510` (`else CHECK(false, "FLASH_MOE_DN_FX handles at most 32 rows ...")`, текст
обрезан) и `flash.cu:8468` (`CHECK(nt <= 4, ...)` в `moe_wf`). `CHECK` -> `qe_fatal_check()` ->
abort (`common.h:41-49`), обе стоят в середине forward-а. Достижимо: `FLASH_MOE_G=0` или
`FLASH_ROUTE=2` при m>32 (теперь норма, 8272) и `FLASH_MOE_DN_FX=1` (следует из
`FLASH_ATTN_CHUNK=1`, `flash.cu:3516`) на негрупповом пути. Коммит обещает "lift the ceiling ...
the FX MoE CHECK", но ветки не подняты, а запрещены, хотя `k_moe_gu`/`k_moe_dn` уже генеричны
по NT, а `NT_LAUNCH` инстанцирует 5..8 (`flash.cu:405-414`). Класс тот же, что исторический
abort `gemv m<=32`.
Фикс: дописать `else if (nt == 5..8)` в обе ручные цепочки (`k_moe_dn<5..8,true,false,WF>`,
`k_moe_gu<5..8,WF>`), `CHECK` оставить только для `m > MAXM`; либо клампить план строк к 32 при
этих режимах в `flash_capi.cpp:8272` — тогда CHECK недостижим.

### R3. Смена алгоритма HC на границе 32/33 строк ломает обещанную детерминированность
`flash.cu:7000-7013`: при `hc_dec_max < m <= MAXM` идёт prefill-путь `hcd_pf2` ("staged
activations + K-split atomics") вместо decode-пути `k_hcd_s`. Значит один и тот же запрос при
9+ последовательностях считается другим ядром, чем при c=1..8 (затронут весь шаг, не только
строки 32..63). `docs/advanced.md:118` для `FLASH_ATTN_CHUNK=1` обещает "the same text whatever
shares a step"; атомарная сумма K-сплитов (без `FLASH_DETERMINISTIC=1`) не воспроизводима и
между запусками. "byte-identical" в отчёте коммита измерено на флагах off при низком c, т.е.
границу 32/33 не задевает.
Фикс: при `dn_fx_` (или всегда, когда `hcs_` доступен) держать decode-ветку — `hc_dec_max = MAXM`
(лестница `k_hcd_s`/`k_hcu` покрывает 8 тайлов), либо явно описать границу в docs/advanced.md.

### R4. Тесты фиксируют копии, а не движок: MAXM/kMaxStepOut можно поменять, тесты останутся зелёными
`step_budget.h:11` утверждает "The engine includes this header from flash.h and keeps its own
names (MAXM, kMaxStepOut) as aliases, so there is one definition". Фактически `flash.h` его не
включает, `MAXM`/`kMaxStepOut` объявлены независимо (`flash.h:151,153`), `flash_ycond.h` движок
тоже не включает. Тесты проверяют собственные константы (`flashstep::kRows/kStride`,
`ycond::plan`) — 1:1 копию выражения из `flash.cu:6988/6999/7000`.
Фикс: `#include "flash/step_budget.h"` в `flash.h` + `static_assert(MAXM == flashstep::kRows &&
kMaxStepOut == flashstep::kStride)`; в `hc_read` вызывать `ycond::plan`, а не переписывать его.

## NOTE

### N1. Off-by-one в host-копии lookup: `out[31]` затирается драфтом при L >= 31
`flash_kernels.cuh:7357`: `if (i < 31) out[1 + i] = ...` — при i=30 пишется `out[31]`, т.е. ровно
слово `s` из строки выше (`out[31] = s`), и `lookup_match()` (`flash.h:1028`) вернёт id токена
вместо длины совпадения. Достижимо при lmax >= 31 (`FLASH_LK_LMAX`/`lk_rp`, ветка разрешает до
`MAXP-1 = 63`, `flash.cu:3749`); влияет только диагностика/статистика. Фикс: `if (i < 30)`.

### N2. `k_jobs` на QFN-сборке — в 668 байтах от лимита static shared (48 KiB)
`flash_kernels.cuh:5886-5894`: `ksel[NE][MAXM+4]` = 512*68 = 34,816 B, `wsel`/`isel` 2*2,560,
`hitm` 2,048, `jst/jct/hl` 6,156, `shw`/`shg`/`wtot` 340, `nhit` 4 -> итого **48,484 B** из
49,152 (QFN: NE=512, TOPK=10; на QE_Q35 NE=256 — 26 KiB, запас есть). Опт-ин dynamic shared
сделан для `k_moe_dn_g`, для `ksel` — нет. Фикс: `ksel` в dynamic shared или `ksel[NE][36]`
двумя проходами по 32 строки.

### N3. `qe_step_batch` пропускает 64 слота при контракте "n <= 32"
`flash_capi.cpp:8235`: `CHECK(n >= 1 && n <= MAXM, ...)` — теперь 64, а документировано `n <= 32`
(`server/qe_capi.h:98`) и буфер сервера `32 * 64` (`server/engine.py:207`). Страховка перестала
соответствовать контракту: при 33+ слотах `sl.at()` бросит вне try/catch (terminate).
Фикс: `n <= kMaxSlots`.

### N4. `k_lk_agree` на 128 потоков не считает расхождения в словах >= 32
`flash.cu:12438`: `if (__any_sync(0xffffffffu, d) && i == 0)` — `i == 0` есть только в warp 0,
поэтому `lkdiff_` не увидит расхождений в драфтах (слова 32..64), ради которых заводился.
Фикс: `if (__syncthreads_or(d) && i == 0)`.

### N5. Висячая ссылка и устаревшие комментарии
`tests/step_budget_unit.cpp:12` ссылается на `docs/TEST-GAPS.md`, которого нет. `flash.h:120`
говорит "48 at 44 rows", хотя `4 + MAXP = 68`. `flash.h:158`, `flash_seq.cu:168`,
`flash_kernels.cuh:5963` всё ещё пишут "<= MAXM segments" / "m <= 32 rows" при `kMaxSlots = 32`.

## Проверено и чисто (не переаудировать)
- 64-битные маски строк: `nf_check`/`take_nf`/`put_nf`, `bapply` (`flash_capi.cpp:8059-8060`),
  `FE::take_nf`/`bin` (744-746), `flash_pp.cpp:1227-1228` — сдвиги защищены
  (`x >= 64 ? ~0ull : (1ull << x) - 1`, `r0/off < 64`), формат `0x%llx` согласован.
- C API: шаг 64 инта на слот выдержан в `batch_finish` (`flash_batch.cuh:1134`), `bapply`
  (8073-8074), `ppb_apply` (837-841) и очереди `ppb_out`; `cnt <= 64` (клэмп `k_accept_b`
  недостижим, т.к. `kl <= rows-1 <= 63`).
- Бюджет "R раундов x rows <= 64": `rmax = min(R, 64/(kb+1))` (7907) и `per = max(kb+1, 64/R)`
  (7947) вместе дают `R*rows <= 64` при любом R (два случая: `R <= 64/(kb+1)` и `R >`); CHECK
  на 7998 недостижим, пока кламп жив.
- Границы 64-строчных буферов: `em` шаг `MAXM+2 = 66` (токены 1..64, lookup-слово 65), `svt`
  шаг `MAXM+1`, `vtok`/`dr` по 64, `bdr` `MAXM*MAXM`, `lk` 65 слов при `L <= 63`, `lkall_`.
- По-строчные счётчики нитей: `k_bmeta<<<1,MAXM>>>` (поток на строку), `k_jobs`/`k_jobs_p` (страйд-цикл,
  `jrow` pos <= 63 -> индекс 64 < 65), `k_accept_b`, `k_argmax_conf_final`, `k_vtok_lk`.
- Сам фикс `flush_y`: `hcs`/`mid`/`flush` держат инвариант "ровно один из {hcs, flush} на
  split-пути"; оба новых CPU-теста проходят (step_budget_unit: ok; yflush_unit: ok, old_bad=241).

## Что прогнать до мержа
1. `python3 tests/test_batch.py 200 12` и `200 16` (bit-exact batch vs alone) — на текущем
   дереве ожидаю FAIL из-за B1; после фикса PASS.
2. CPU: `step_budget_unit`, `yflush_unit` (зелёные), плюс `ctest -R 'step_budget|yflush'`.
3. `FLASH_ROUTE=2` + c=8 (или `FLASH_MOE_G=0`) — убедиться, что нет abort-а (R2).
4. `FLASH_ATTN_CHUNK=1` при c=1 и c=16 на одном промпте: тексты должны совпасть (R3).
