# COMMIT-MESSAGES: разбор и переписанные сообщения шести PR

Что это: ревью сообщений коммитов шести веток `pr/*` (база `df5f18d`, upstream QEngine 2.3.0) по семи критериям приёмки
и готовые к вставке переписанные сообщения. Текст, а не правки: ни один коммит, файл и ни одна ветка репозитория не
менялись; этот документ — единственный новый файл (незакоммиченный).

Критерии, по которым судил каждый абзац (K1–K7):

| # | критерий | как проверял |
|---|---|---|
| K1 | субъект говорит, что меняется, императив, <= 72 | длина, форма, сверка с diff |
| K2 | тело говорит ПОЧЕМУ и несёт измерение (имя арма + число) | поиск чисел и армов в diff и в docs/ |
| K3 | нет утверждения, не подтверждённого diff (или подтверждённого не тем) | `git diff <parent>..<sha>` построчно |
| K4 | нет филлера («significant improvement», «great») | чтение |
| K5 | назван флаг и его дефолт | сверка с `env_int(...)` в коде |
| K6 | названы тесты | ctest-цели и CMakeLists в diff |
| K7 | 72 колонки, без хвостовых пробелов, эмодзи, Co-authored-by | измерено скриптом |

## 0. Как читалось и что здесь важно знать

```
git -C /home/aleksei/Projects/homelab/ai/qengine log -1 --format=%B <sha>
git -C /home/aleksei/Projects/homelab/ai/qengine diff <parent>..<sha>          # собственный diff ветки
git -C /home/aleksei/Projects/homelab/ai/qengine log --format=%B -40 df5f18d  # стиль upstream
git -C /home/aleksei/Projects/homelab/ai/qengine log --format=%B -30 HEAD     # стиль форка
```

**Ветки не плоские.** `pr/1` отрезана от `df5f18d`; `pr/2`, `pr/3`, `pr/4` — стек на `pr/1` (их родитель `69b4c7e`);
`pr/5` и `pr/6` — снова от `df5f18d`. Поэтому `diff df5f18d..<branch>` для 2–4 показывает накопленный diff (у `pr/2`
в нём 12 файлов `pr/1`), а собственный diff — только `<parent>..<sha>`:
`d597291` — 3 файла (+171/−4), `e4c714b` — 1 файл (+55/−2), `53c0067` — 5 файлов (+320/−1). Всё ниже судит только
собственный diff; иначе `pr/3` приписывается 12 файлов, которых он не трогает.

**Стиль репозитория — две разные конвенции.** Upstream (`df5f18d`) — релиз-ноты: субъект `Область: что` (не императив)
и буллеты `- файл/область: что изменилось (и почему сломалось)`. Пример («QEngine 2.2.0: Docker build fix»):

> - .dockerignore: the converter files (tools/qengine_convert.py, tools/import_checkpoint.py) are in the image build
>   context again; the image build stopped at their COPY

Ширину 72 upstream не соблюдает: в 40 последних сообщениях есть строки до 595 символов (длинные буллеты). Форк —
другая крайность: одна строка `область: утверждение с числами`, до 274 символов, без тела. Шесть PR-сообщений —
третья конвенция: kernel-style эссе (императивный субъект + 11–20 строк прозы в 73–80 колонок). Переписанные версии
ниже держат upstream-форму (субъект + буллеты), 72 колонки и ≤ 12 строк тела, чтобы maintainer читал холодным.

Проверено по всем шести: хвостовых пробелов нет, эмодзи нет, `Co-authored-by`/`Signed-off-by` нет, табов нет.
Субъекты — 25–64 символа, все укладываются в 72.

## 1. Сводка

| # | ветка | коммит | субъект, симв. | тело, строк | строк > 72 | арм/секция docs в тексте | тесты в тексте | вердикт |
|---|---|---|---|---|---|---|---|---|
| 1 | pr/1-wide-verify | 69b4c7e | 27 | 18 | 14 | нет | нет (2 новых ctest) | переписать |
| 2 | pr/2-evrows-budget | d597291 | 64 | 20 | 14 | нет (числа есть) | нет | переписать |
| 3 | pr/3-batch-invariant | e4c714b | 58 | 16 | 10 | нет | нет, и тестов нет | переписать |
| 4 | pr/4-drafter-guards | 53c0067 | 60 | 16 | 12 | нет | нет (flash_guards_unit) | переписать |
| 5 | pr/5-prefill-timer | f30ddb8 | 57 | 17 | 12 | нет (числа есть) | нет, и тестов нет | переписать |
| 6 | pr/6-agentload | 8f7db91 | 25 | 11 | 7 | нет | назван `--self-test` | переписать |

Переписать нужно **6 из 6**: ни одно не проходит K2 (нет ни одного имени арма или секции документа), пять из шести
не проходят K6, все шесть не проходят K7 по ширине. Ни в одном нет филлера в духе «significant improvement» (K4) —
проблема не в тоне, а в том, что тела написаны для человека, который уже читал docs/ форка.

---

## 2. PR-1 — `pr/1-wide-verify`, 69b4c7e (12 файлов, +441/−98, база df5f18d)

Что в diff: `MAXM` 32→64 и `MAXP` 17→64, `kMaxSlots` остаётся 32, 64-битные маски и `nf_check`/`take_nf`, `IDX_TAIL`
32→128, лестница `NT_LAUNCH` 4→8 плиток, `dn_g_smem` 32→64 KiB, `CHECK(nt <= 4)` в негрупповом MoE, новый
`src/flash/step_budget.h` (kRows = kStride = 64), `lkb::seg_rows`, клэмп `R * rows` в `ppb_step` и два новых ctest.

### 2.1 Текущее сообщение

```text
flash: verify up to 64 rows

The batched verify step was capped at 32 rows (MAXM) and 17 (MAXP), and the
32-bit assumptions around that ceiling silently corrupted every row above the
32nd: the row metadata covered 32 rows, the 8-row tile ladder stopped at 32,
the FX down-projection and the confidence head scanned 32 rows, the router's
split-K gemv aborted above 32 rows, and the non-finite masks were 32-bit.

Lift the ceiling to 64 rows: MAXM/MAXP 64, kMaxSlots stays 32 as the slot cap,
IDX_TAIL 128 for the verify tail, 64-bit row masks and nf_check/take_nf, one
thread per row for k_bmeta, the 5..8 tile ladder, the FX MoE CHECK, the lookup
word count and the agreement kernel. A step's committed tokens and its row
budget are clamped to the caller's 64-int stride, and the per-segment row
limit is derived from the rows the caller asked for (lkb::seg_rows).

The default path is unchanged: the wide plan is opt-in through FLASH_BLK_LMAX,
and FLASH_HC_DEC_MAX defaults to 32 so rows above the decode-HC ceiling flush
first instead of silently taking the wide decode-HC path. Measured on the
pipeline: 32 rows are 3.2-3.4x lookup off at c=1, and the replies are
byte-identical with every flag off (sha256 e405689e2fa1379c, flag matrix 12/12).
```

### 2.2 Разбор

| # | утверждение | вердикт |
|---|---|---|
| 1 | `flash: verify up to 64 rows` | **K1 ok.** 27 символов, императив, что меняется — ясно. «verify up to 64 rows» читается как «проверять до 64 строк», что и есть правда. |
| 2 | `The batched verify step was capped at 32 rows (MAXM) and 17 (MAXP) and the 32-bit assumptions ... silently corrupted every row above the 32nd` | **K3 частично.** Список подтверждается построчно (метаданные строк, лестница, FX down-projection, confidence head, split-K gemv, 32-битные nf-маски), но «silently» и «the router's split-K gemv aborted» в одном перечислении: abort — не тихое повреждение. Точная картина: часть путей отбрасывала строки, часть падала. |
| 3 | `... the FX MoE CHECK ...` | **K3 провал (по метке).** В diff два разных места: `dn_g_smem` (FX down-projection, smem 32→64 KiB) и `CHECK(nt <= 4, "FLASH_MOE_G=0 / FLASH_ROUTE=2 ...")` — это негрупповой MoE, к FX не относится. Проверяющего ждёт поиск несуществующего «FX MoE CHECK». |
| 4 | `A step's committed tokens and its row budget are clamped to the caller's 64-int stride, and the per-segment row limit is derived ... (lkb::seg_rows)` | **K3 ok.** `per = max(kb + 1, kMaxStepOut / R)`, `CHECK(toks[j].size() <= kMaxStepOut)`, `step_budget.h`, `seg_rows` — всё в diff. |
| 5 | `The default path is unchanged: the wide plan is opt-in through FLASH_BLK_LMAX ... FLASH_HC_DEC_MAX defaults to 32` | **K5 частично.** У `FLASH_HC_DEC_MAX` дефолт назван (32, верно). У `FLASH_BLK_LMAX` дефолта нет (8; 16 на втором сайте `flash_seq.cu`), и сам флаг этим diff не меняется — для upstream это ссылка в пустоту. |
| 6 | `Measured on the pipeline: 32 rows are 3.2-3.4x lookup off at c=1` | **K2/K3 частично.** Число реально: `docs/W64.md` §3, армы `f_w31` против `f_off`, 1028/1069/1106 против 318/318/330 tok/s. Но это выигрыш lookup-ширины в дереве форка; подъём потолка — лишь условие, при котором такая ширина возможна. В тексте читается как выигрыш от этого патча. |
| 7 | `and the replies are byte-identical with every flag off (sha256 e405689e2fa1379c, flag matrix 12/12)` | **K3 провал.** `e405689e2fa1379c` — это sha256[:16] образа `w64-all2`, совпавший с `w64-ks32` (W64 §10.1), то есть хеш контейнера, а не ответов. И §10.2 сам признаёт: два из 12 флагов (`FLASH_DMTP`, `FLASH_DRF_T`) в дереве не существуют, матрица всё равно показала IDENTICAL — «12/12» включает два no-op. |
| 8 | тесты не названы | **K6 провал.** +83 строки `tests/step_budget_unit.cpp`, +79 `tests/yflush_unit.cpp`, оба в `CMakeLists.txt`. |
| 9 | 18 строк тела, 14 строк > 72 | **K7 провал** (длина и ширина); пробелы/эмодзи — ok. |
| 10 | ни одного имени арма/секции | **K2 провал.** Числа есть, привязки нет. |

**Побочно (важно для ревью, не для сообщения):** строки выше 32-й раньше оставались на предыдущем слое
(`k_hcu` пишет `x_` только для `tok <= 8*NT`) — это и есть «баг 33-й строки», в сообщении он не назван, хотя это
лучшее объяснение «зачем».

### 2.3 Переписанное сообщение

```text
flash: raise the verify row ceiling from 32 to 64

- MAXM/MAXP 32/17 -> 64/64, kMaxSlots stays 32; the 32-bit row
  state goes too: masks, nf_check/take_nf, IDX_TAIL 128, k_bmeta
  one thread per row, 5..8 tiles, kLkWords 1 + 64.
- rows above 32 kept the previous layer (k_hcu writes only tok
  <= 8*NT); non-grouped MoE now CHECKs nt <= 4 (FLASH_MOE_G=0,
  FLASH_ROUTE=2).
- price: k_moe_dn_g smem 32 -> 64 KiB, +4.5 %/launch at c=8 for the
  FX down-projection (docs/W64.md §6); tests: step_budget_unit,
  yflush_unit.
- FLASH_HC_DEC_MAX defaults to 32, FLASH_BLK_LMAX is 8/16: an unset
  run is byte-identical (W64 §10.1), and the 3.2-3.4x at 32 rows is
  arm f_w31 vs f_off (§3).
```

---

## 3. PR-2 — `pr/2-evrows-budget`, d597291 (3 файла, +171/−4, стек на pr/1)

Что в diff: `lkb::cap` — равная доля вместо «взять всё, что осталось»; новые `lkb::row_ceiling` (= n·(kb+1)+14) и
`lkb::alloc_rows` (пропорционально ценности + water-fill); блок в `PpEngine::bg_task` под `FLASH_PPB_EVROWS`;
`tests/lk_budget_unit.cpp` переписан под новые значения `cap()` (например `cap(32,8,2)` было 10, стало 2).

### 3.1 Текущее сообщение

```text
flash: split the launch's row budget by value (FLASH_PPB_EVROWS)

The persistent pipeline sized every segment from lkb::cap(MAXM, ncall, kb) -
the slots of the CALL - while a launch carries one group of the call: with four
slots in two groups, each launch planned 28 of its 64 rows (44 %) and the row
fit then cut the long segments back one by one.

lkb::cap now hands a segment an equal share of what is left, and
lkb::alloc_rows re-spends the group's budget by value: every segment keeps its
plain kb + 1 rows, the slack goes in proportion to the drafts the segment is
expected to use, capped by its own match and by lkb::row_ceiling (the measured
17-row optimum: nrun * (kb + 1) + 14), with the remainder water-filled one row
at a time. FLASH_PPB_EVROWS defaults to 1; with lookup off the block is skipped
(FLASH_PP_LOOKUP reads 0 in bg_task now, not 1).

Numbers, with the artifact called out: +3.4 % at a fixed 31 rows (751.3 ->
777.0 tok/s, stdev 2-3, t about 12) and +1.20 % under saturation (814.1 ->
823.9, p=0.024), parity 4/4, goodput unchanged. The +22.6 % aggregate of the
first run was measured with two requests on four seats and is not claimed here.
The cap change alone (EVROWS=0) has no dedicated arm yet: it is a different
allocation rule for every multi-slot plan, so a reviewer should treat it as a
behaviour change even with the new flag off.
```

### 3.2 Разбор

| # | утверждение | вердикт |
|---|---|---|
| 1 | `flash: split the launch's row budget by value (FLASH_PPB_EVROWS)` | **K1 ok.** 64 символа, что меняется и под каким флагом. |
| 2 | `The persistent pipeline sized every segment from lkb::cap(...) ... with four slots in two groups, each launch planned 28 of its 64 rows (44 %) and the row fit then cut the long segments back one by one` | **K3 провал, и это худшее место в PR-2.** 28 из 64 — это результат НОВОГО `cap()` в этом же коммите (2 сегмента × (1 + 13)); старый `cap(64,4,2)` = 54, то есть план был 2 × 55 = 110 строк, и `fit()` резал 110 → 64. Плюс предложение самоопровергается: план на 28 из 64 нечего резать фитом. Проверяющий, открыв родительский коммит, найдёт 54, а не 13. |
| 3 | `lkb::cap now hands a segment an equal share of what is left, and lkb::alloc_rows re-spends the group's budget by value ... capped by its own match and by lkb::row_ceiling (the measured 17-row optimum: nrun * (kb + 1) + 14), with the remainder water-filled` | **K3 ok** по коду (`alloc_rows`: пропорция, потом water-fill; `row_ceiling(64,1,2)=17` в тесте). Но не сказано то, что форк сам пометил как открытый вопрос: `row_ceiling` — формула НА ЗАПУСК, а передаётся как потолок сегмента, при n=2 план доходит до 40 строк (`docs/EVROWS2.md` §5.4). Для ревью это первое, о чём спросят. |
| 4 | `FLASH_PPB_EVROWS defaults to 1; with lookup off the block is skipped (FLASH_PP_LOOKUP reads 0 in bg_task now, not 1)` | **K3/K5 частично.** Дефолт 1 — верно (`env_int("FLASH_PPB_EVROWS", 1)`). Но в родителе `bg_task` вообще не читал `FLASH_PP_LOOKUP` — «now, not 1» описывает разницу с деревом форка, а не с базой PR; для upstream фраза бессмысленна. И скрыто второе условие: блок работает только при `g.cur.size() > 1` (то есть `FLASH_PPB_GROUPS` > 1). |
| 5 | `Numbers, with the artifact called out: +3.4 % at a fixed 31 rows (751.3 -> 777.0 tok/s, stdev 2-3, t about 12) and +1.20 % under saturation (814.1 -> 823.9, p=0.024), parity 4/4, goodput unchanged` | **K2 ok по числам, провал по арму.** Всё сходится с `W64` §8.8 (`evclean`: 751.3→777.0, Welch ≈12) и §8.6 (`evs`: 814.1→823.9, p=0.024), goodput 0 (`abrand`, `paced`). Но имена армов `evclean`/`evs` не названы, секции не указаны. |
| 6 | `The +22.6 % aggregate of the first run was measured with two requests on four seats and is not claimed here` | **K3 ok, честно** (`W64` §8.8 прямо помечает число как артефакт). Единственная честная оговорка в шести сообщениях. |
| 7 | `The cap change alone (EVROWS=0) has no dedicated arm yet ... treat it as a behaviour change even with the new flag off` | **K3 ok по сути** — и это самый важный факт для ревью, но он стоит последним, после чисел, и в виде извинения. |
| 8 | тесты не названы | **K6 провал.** `tests/lk_budget_unit.cpp` не только расширен — в нём изменены ожидания `cap()` (10→2), то есть тест и есть доказательство смены семантики. |
| 9 | 20 строк тела, 14 строк > 72 | **K7 провал.** |

### 3.3 Переписанное сообщение

```text
flash: split the launch's row budget by value (FLASH_PPB_EVROWS)

- a launch carries one group, but segments were sized from the CALL's
  slots: cap(64,4,2) = 54, 55 rows each, and fit() cut them back.
- cap() now hands an equal share (13 drafts, 28 rows); row_ceiling()
  = n * (kb + 1) + 14, alloc_rows() spends the slack by draft value.
  The ceiling is per launch: at n = 2 a plan reaches 40 rows (§5.4).
- FLASH_PPB_EVROWS defaults to 1, but needs lookup on (FLASH_PP_
  LOOKUP=1, 0 here) and > 1 segment in a group; EVROWS=0 keeps a
  new cap rule for every multi-slot plan, with no arm of its own.
- evclean +3.4 % at fixed width 31 (751.3 -> 777.0 tok/s, stdev
  2-3, t 12), evs +1.20 % at 4 x 4 (814.1 -> 823.9, p = 0.024),
  parity 4/4, goodput flat; W64 §8.6, §8.8, not the +22.6 %.
- tests: lk_budget_unit (cap, row_ceiling, alloc_rows).
```

---

## 4. PR-3 — `pr/3-batch-invariant`, e4c714b (1 файл, +55/−2, стек на pr/1)

Что в diff: `batch_invariant()` в `flash.cu`; пины `dn_fx_ = 1`, `qd_mint = -DMIN`, `kv1_dec() = true`,
`g_rows_min = MAXM + 1`; 11 отказов через `CHECK(false, ...)`; строка в stderr с ценой −5.6 %; тестов нет.

### 4.1 Текущее сообщение

```text
flash: batch-invariant decode mode (FLASH_BATCH_INVARIANT)

A decode row's logits currently depend on the step's row count m: the row
metadata, the MoE job split, the decode key split, the attention layout and
the decode-HC ceiling all pick a different kernel or arithmetic depending on
how many rows the launch carries. FLASH_BATCH_INVARIANT=1 pins every one of
those choices for the decode path: exact fixed-point MoE down sums, the
chunked decode key split, one attention layout, the row-GEMV family off, and
FLASH_HC_DEC_MAX at least MAXM.

The combinations that cannot be made invariant are refused by name instead of
degrading silently: FLASH_ATTN_DEC=0, FLASH_ATTN_DMIN<=0, FLASH_ATTN_CHUNK=0,
FLASH_MOE_DN_FX=0, the non-grouped Router/Route, FLASH_DEC_INV=0,
FLASH_ROWS_GEMV in 1..MAXM, FLASH_HC_DEC_MAX < MAXM, FLASH_ELC=1, FLASH_FZAR=1.

The switch is off by default. It costs 5.6 % at 32 rows (993.8 -> 938.2 tok/s)
and it is a necessary, not a sufficient condition: 49-row parity is still 2/4
with it on, because the remaining divergence is outside these kernels.
```

### 4.2 Разбор

| # | утверждение | вердикт |
|---|---|---|
| 1 | `flash: batch-invariant decode mode (FLASH_BATCH_INVARIANT)` | **K1 ok.** 58 символов, что и под каким флагом; императива нет, но в этом репозитории субъект и не императивный. |
| 2 | `A decode row's logits currently depend on the step's row count m: the row metadata, the MoE job split, the decode key split, the attention layout and the decode-HC ceiling all pick a different kernel or arithmetic` | **K3 ok** — совпадает с комментарием в diff (k_bmeta, список джобов MoE, `qd_mint`, `kv1_dec`, семейство HC). |
| 3 | `FLASH_BATCH_INVARIANT=1 pins every one of those choices ... and FLASH_HC_DEC_MAX at least MAXM` | **K3/K5 частично.** `FLASH_HC_DEC_MAX` не «пинится»: при значении < MAXM переключатель отказывается стартовать (`CHECK`), и это же значение перечислено ниже в отказах. Один и тот же флаг в списке пинов и в списке отказов — противоречие, которое проверяющий заметит. |
| 4 | `The combinations ... are refused by name instead of degrading silently: FLASH_ATTN_DEC=0, FLASH_ATTN_DMIN<=0, FLASH_ATTN_CHUNK=0, FLASH_MOE_DN_FX=0, the non-grouped Router/Route, FLASH_DEC_INV=0, ...` | **K3 частично.** Список полный, но `FLASH_ATTN_CHUNK=0` и `FLASH_MOE_DN_FX=0` отказывают только когда выставлены явно (`env_set`), иначе переключатель сам ставит нужное значение; «the non-grouped Router/Route» — размыто, в коде это `FLASH_MOE_G=0` и `FLASH_ROUTE=2`. |
| 5 | `The switch is off by default. It costs 5.6 % at 32 rows (993.8 -> 938.2 tok/s)` | **K2/K5 ok.** −5.59 % сходится с `W64` §6 (строка «938.2 (−5.59 %) with MOE_DN_FX explicit»), дефолт 0. |
| 6 | `and it is a necessary, not a sufficient condition: 49-row parity is still 2/4 with it on` | **K3 частично.** Арм на 49 строках — `x_w48_both` = `FLASH_MOE_DN_FX=1` + `FLASH_ATTN_CHUNK=1` (`W64` §6), а не сам `FLASH_BATCH_INVARIANT=1`; «with it on» — экстраполяция с комбинации флагов на переключатель. Для честности надо назвать арм. |
| 7 | не сказано, что без явного `FLASH_HC_DEC_MAX=64` режим не включается | **K3/K5 провал по полноте.** Это первое, обо что споткнётся пользователь: дефолт `FLASH_HC_DEC_MAX` = 32 (его вводит PR-1), а `MAXM` = 64 → `CHECK` при старте. |
| 8 | тестов нет и это не сказано | **K6 провал.** В `PR-PLAN.md` прямо: «Тесты: нет (CPU-тест не достаёт flash.cu); 11 отказов прогнаны через env вручную». Это надо писать в сообщении, а не умалчивать. |
| 9 | 16 строк тела, 10 строк > 72 | **K7 провал.** |

### 4.3 Переписанное сообщение

```text
flash: pin the decode path against the row count (FLASH_BATCH_INVARIANT)

- a row's logits follow the step's row count m: row metadata, MoE
  job list, key split, attention layout, decode-HC ceiling.
- it pins them (dn_fx_ = 1, qd_mint = -DMIN, kv1_dec(), g_rows_min
  = MAXM + 1) and refuses rather than degrades: FLASH_ATTN_DEC=0,
  FLASH_ATTN_DMIN<=0, FLASH_ATTN_CHUNK=0, FLASH_MOE_DN_FX=0 (those
  two only when set), FLASH_MOE_G=0, FLASH_ROUTE=2, FLASH_DEC_INV=0,
  FLASH_ROWS_GEMV 1..MAXM, FLASH_ELC=1, FLASH_FZAR=1, HC_DEC_MAX<MAXM.
- default 0, and an explicit FLASH_HC_DEC_MAX=64 is required. Price
  at 32 rows: 993.8 -> 938.2 tok/s, -5.6 % (docs/W64.md §6).
- necessary, not sufficient: 49 rows stay 2/4 with those flags
  (arm x_w48_both); the rest is outside these kernels (W64 §6).
- no test: CPU tests cannot reach flash.cu, the refusals ran by hand.
```

---

## 5. PR-4 — `pr/4-drafter-guards`, 53c0067 (5 файлов, +320/−1, стек на pr/1)

Что в diff: новый `src/flash/flash_guards.h` (`fg_warm_note`, `fg_width_check`, счётчики по (worker, slot, drafter)),
вызов `fg_warm_note` в `Worker::batch_finish` под `has_mtp_ && bnseg_ == 1`, `tests/flash_guards_unit.cpp` (+176) и
регистрация в `CMakeLists.txt`. Больше ничего: ни `flash_dfl.cuh`, ни вызова `fg_width_check` в движке.

### 5.1 Текущее сообщение

```text
flash: drafter warmup and plan-width guards (FLASH_DRF_WARM)

A draft-only / MTP checkpoint under pipeline parallelism can start without an
error at a near-zero accept rate, and a plan that carries more draft rows than
the step actually writes makes a later read take stale rows - both silent.

The guard counts, per (worker, slot, drafter), the steps a drafter ran, the
drafts it offered and the drafts it accepted. After FLASH_DRF_WARM steps a
window with drafts offered and none accepted reports the drafter, the mode and
the hint; FLASH_DRF_WARM_STRICT=1 turns that report into the process abort.
A second check requires the drafts a step wrote to equal the drafts its plan
carries, so a short write is reported instead of read as an older chain. An
MTP acceptance cannot mask a dead DFlash2 window and vice versa.

The flag defaults to 0 (off) for the upstream default; 32 is the value the
fork measured with. The step hook samples the MTP chain in batch_finish, the
only drafter this tree carries: the batched DFlash2 chain and its per-slot
ring fields stay on the fork.
```

### 5.2 Разбор

| # | утверждение | вердикт |
|---|---|---|
| 1 | `flash: drafter warmup and plan-width guards (FLASH_DRF_WARM)` | **K1 ok.** 60 символов, что меняется и под каким флагом. |
| 2 | `A draft-only / MTP checkpoint under pipeline parallelism can start without an error at a near-zero accept rate` | **K3 ok** — класс бага задокументирован (`docs/DEAD-ENDS.md` п. 1, `docs/GUARDS.md` §0, vLLM #71719). |
| 3 | `and a plan that carries more draft rows than the step actually writes makes a later read take stale rows - both silent` | **K3 частично.** Второй класс описан (`DEAD-ENDS.md` п. 2, SGLang #34189), но в ЭТОЙ ветке нет пути, который бы его ловил (см. строку 6). Как описание класса — верно, как описание этой ветки — нет. |
| 4 | `The guard counts, per (worker, slot, drafter), the steps a drafter ran, the drafts it offered and the drafts it accepted` | **K3 частично.** Таблица `FgKey` действительно трёхкомпонентная, но единственный вызов в ветке жёстко передаёт `drafter = 0` и срабатывает только при `has_mtp_ && bnseg_ == 1`. «Per drafter» — возможность структуры, а не поведение ветки. |
| 5 | `After FLASH_DRF_WARM steps a window with drafts offered and none accepted reports the drafter, the mode and the hint; FLASH_DRF_WARM_STRICT=1 turns that report into the process abort` | **K3 ok** (`fg_warm_fail`: печать + `qe_fatal_check()` только при strict). Замечание: комментарий в самом `flash_guards.h` всё ещё говорит «stops the process» — сообщение верное, комментарий устарел; править надо комментарий. |
| 6 | `A second check requires the drafts a step wrote to equal the drafts its plan carries, so a short write is reported instead of read as an older chain` | **K3 провал — худшее утверждение из шести сообщений.** В этой ветке `fg_width_check()` не вызывается ниоткуда, кроме юнит-теста. Единственный боевой call site — `Worker::dfl_batch` в `src/flash/flash_dfl.cuh` (см. `docs/GUARDS.md` §3.4), а этот файл в PR не входит: батчевый DFlash2 остаётся в форке. Проверяющий сделает grep по `fg_width_check` и получит только тест. |
| 7 | `An MTP acceptance cannot mask a dead DFlash2 window and vice versa` | **K3 провал.** В upstream-дереве DFlash2 нет (сообщение само это говорит следующей фразой), а единственный хук помечает каждый шаг как `mtp`. Утверждение невозможно проверить — и невозможно нарушить. |
| 8 | `The flag defaults to 0 (off) for the upstream default; 32 is the value the fork measured with` | **K5 ok** — лучший флаг-абзац из шести (дефолт и измеренное значение). Осторожно: `docs/GUARDS.md` §5 говорит «default 32» — это документ устарел, сообщение верно по коду (`env_int("FLASH_DRF_WARM", 0)`). |
| 9 | `The step hook samples the MTP chain in batch_finish, the only drafter this tree carries` | **K3 частично:** верно, но скрыт гейт `bnseg_ == 1` — многопользовательские шаги (C > 1) не сэмплируются вовсе, а именно там форк и работает (8 слотов). |
| 10 | нет ни одного числа, зачем страж нужен | **K2 провал.** Доказательство есть: `DFLASH2-C1-BISECT.md` — AL 4.24 → 1.04, 420.6 → 96.1 per-stream, 11 принято из 573 (`W64` §8.15). Без него сообщение читается как «добавили полезную проверку». |
| 11 | тесты не названы | **K6 провал:** +176 строк `tests/flash_guards_unit.cpp`, каждый abort-сценарий в `fork()`. |
| 12 | 16 строк тела, 12 строк > 72 | **K7 провал.** |

### 5.3 Переписанное сообщение

```text
flash: warn when a drafter accepts nothing (FLASH_DRF_WARM)

- a draft-only / MTP checkpoint under PP can start with accept ~0
  and no error (vLLM #71719): it reads as slow, not as broken.
- the guard counts steps, drafts offered and accepted per (worker,
  slot, drafter) in batch_finish; after FLASH_DRF_WARM steps (default
  0; 32 is the fork's value) a window with drafts and no acceptance
  prints the drafter, the mode and the hint; FLASH_DRF_WARM_STRICT=1
  aborts instead (GUARDS.md §5).
- wired for MTP and only when bnseg_ == 1; fg_width_check() ships
  with its test but its call site (dfl_batch) is fork-only (§3.4).
- it caught a real regression: AL 4.24 -> 1.04, 420.6 -> 96.1 per-
  stream, 11 of 573 drafts (DFLASH2-C1-BISECT.md, W64 §8.15).
- tests: flash_guards_unit, one fork() per abort scenario.
```

---

## 6. PR-5 — `pr/5-prefill-timer`, f30ddb8 (3 файла, +75/−11, база df5f18d)

Что в diff: `FLASH_PF_TIMER`/`FLASH_PF_ITL_MS`/`FLASH_PF_SLICE`/`FLASH_PF_TIMER_LOG` и `itl_due()` в `server/app.py`;
слайс и `mbmin` в `ppb_submit`; `FLASH_PPB_DSHARE` 0.5 → 0 при таймере в `flash_pp.cpp`. Тестов в diff нет.

### 6.1 Текущее сообщение

```text
server: slice prefill by an ITL deadline (FLASH_PF_TIMER)

A decode round only ran at a prefill pass boundary, so a decoder waited for a
whole pass (about 0.55 s on two cards whatever its rows) before its next
token. With FLASH_PF_TIMER=1 the prefill work is cut into slices of
FLASH_PF_SLICE rows (default 2048, the engine's own busy micro-batch) and the
server checks the oldest decoding sequence's inter-token budget after every
slice: when it is due, exactly one decode round runs before the next slice.
The rows per engine batch stay the default path's, so no larger pass is forced
and no pass is split - only the decision moves from the pass boundary to the
deadline. The decoder time-share window is off while the timer runs; the
engine's micro-batch is capped to the slice.

Off by default. Measured at two load points, and the negative is in the same
PR: paced 3x3 1490.2 -> 1556.0 tasks/h (+4.4 %, inside the noise), TTFT p50
470 -> 414 ms (-12 %), p95 1014 -> 840 ms (-17 %); burst n=3 2071.0 -> 2056.3
tasks/h (-0.7 %), p50 508 -> 514 ms (+1 %), p95 -10 % - the pre-registered
gate is not taken. The order of prefill and decode in server/app.py is the
sensitive change; the engine side is a row cap and the share-window removal.
```

### 6.2 Разбор

| # | утверждение | вердикт |
|---|---|---|
| 1 | `server: slice prefill by an ITL deadline (FLASH_PF_TIMER)` | **K1 ok.** 57 символов, императив, флаг. |
| 2 | `A decode round only ran at a prefill pass boundary, so a decoder waited for a whole pass (about 0.55 s on two cards whatever its rows)` | **K3 ok.** 0.55 s документально: `docs/PREFILL-SCHED.md` §1.4 (переливка host-backed экспертов, «~0.55 s независимо от строк»), `docs/PF-TIMER.md` §0. |
| 3 | `With FLASH_PF_TIMER=1 ... slices of FLASH_PF_SLICE rows (default 2048 ...) and the server checks the oldest decoding sequence's inter-token budget after every slice` | **K5 провал по главному параметру.** Само «бюджет» без числа: `FLASH_PF_ITL_MS` = 120 ms не назван нигде, `FLASH_PF_TIMER_LOG` — тоже. Для ревью это ключевой дефолт: именно 120 ms решает, когда пойдёт раунд. |
| 4 | `The rows per engine batch stay the default path's, so no larger pass is forced and no pass is split - only the decision moves from the pass boundary to the deadline` | **K3 провал (частично).** «Больший пасс не форсируется» — верно. «Строк на батч столько же» — нет: в `ppb_submit` при таймере `mbmin` по умолчанию падает 4096 → slice (2048), то есть меняется ещё и нижняя граница батча планировщика, а не только момент решения. Это ровно то, что проверяющий найдёт в diff. |
| 5 | `The decoder time-share window is off while the timer runs; the engine's micro-batch is capped to the slice` | **K3 ok** (`FLASH_PPB_DSHARE` 0.5 → 0, `share = 0.0`, `qa` выключен, `b = min(b, pf_slice)`). |
| 6 | `Off by default.` | **K5 ok** для главного флага (0), но три остальных флага не названы. |
| 7 | `paced 3x3 1490.2 -> 1556.0 tasks/h (+4.4 %, inside the noise), TTFT p50 470 -> 414 ms (-12 %), p95 1014 -> 840 ms (-17 %); burst n=3 2071.0 -> 2056.3 tasks/h (-0.7 %), p50 508 -> 514 ms (+1 %), p95 -10 % - the pre-registered gate is not taken` | **K2 ok по числам и по арифметике.** Сходится с `W64` §8.5 (paced: off 1490.2 / timer 1556.0, p50 470→414, p95 1014→840) и §8.14 (burst: 2071.0 / 2056.3, p50 508→514, p95 −10 %); пересчёт: +4.4 %, −11.9 %, −17.2 %, −0.71 %, +1.18 %. Армов нет, но точки нагрузки названы. |
| 8 | `The order of prefill and decode in server/app.py is the sensitive change; the engine side is a row cap and the share-window removal` | **K3 частично:** «строка cap» — это и есть `mbmin` (см. строку 4), который меняет план, а не только решение. |
| 9 | тестов нет и это не сказано | **K6 провал.** `itl_due()` — чистая функция на новом поле `t_tok`, её можно проверить без GPU; в diff ни одного теста, в сообщении — ни слова. |
| 10 | 17 строк тела, 12 строк > 72 | **K7 провал.** |

**Замечание по источникам:** `docs/PR-DESCRIPTIONS.md` даёт для burst другие числа (2130 против 2071, +2.85 %). Верные — в `W64` §8.14 и в сообщении; `PR-DESCRIPTIONS.md` устарел, под него сообщение подгонять не надо.

### 6.3 Переписанное сообщение

```text
server: run a decode round on an ITL deadline (FLASH_PF_TIMER)

- a decode round ran only at a prefill pass boundary: a decoder
  waited ~0.55 s on two cards whatever its rows.
- FLASH_PF_TIMER=1 cuts prefill into FLASH_PF_SLICE rows (2048, the
  busy micro-batch) and checks the oldest decoding gap after every
  slice: over FLASH_PF_ITL_MS (120) one decode round. It also drops
  the micro-batch floor FLASH_PPB_MB_MIN 4096 -> the slice and the
  time-share window (DSHARE 0); FLASH_PF_TIMER_LOG counts rounds.
- default 0. paced 3x3: 1490.2 -> 1556.0 tasks/h (+4.4 %, noise),
  TTFT p50 470 -> 414 ms (-12 %), p95 1014 -> 840; burst n=3:
  2071.0 -> 2056.3 (-0.7 %), p50 508 -> 514 (+1 %), p95 -10 %: the
  pre-registered gate is not taken (W64 §8.5, §8.14).
- no test: itl_due() is a pure helper on new state.
```

---

## 7. PR-6 — `pr/6-agentload`, 8f7db91 (1 файл, +2002, база df5f18d)

Что в diff: новый `bench/agentload.py` — closed-loop генератор агентской нагрузки с детерминированными проверками,
`--self-test`/`--plan` офлайн, `--compare`, `--ar-baseline`; ничего не запускает и не трогает GPU.

### 7.1 Текущее сообщение

```text
bench: agent load harness

bench/agentload.py is a closed-loop coding-agent load generator for an
OpenAI-compatible chat server: it plays N independent agents, each running
whole multi-turn tasks with simulated tool latency, and reports solved tasks
per hour (goodput) at a machine-checked quality bar instead of tokens/s.

It attaches to a server that is already running and starts no process of its
own; the server URL is the only network client. --self-test and --plan run
offline (no server, no GPU, no network), which is what a CI target can use.

This is our harness and our task mix, so it is a candidate only: the shape
matches bench/serving_suite.py, but the metric and the task set are ours.
```

### 7.2 Разбор

| # | утверждение | вердикт |
|---|---|---|
| 1 | `bench: agent load harness` | **K1 частично.** 25 символов, но глагола нет и «harness» не говорит, что он делает; «bench: add a coding-agent load harness» — та же длина и понятнее. |
| 2 | `bench/agentload.py is a closed-loop coding-agent load generator for an OpenAI-compatible chat server: it plays N independent agents, each running whole multi-turn tasks with simulated tool latency, and reports solved tasks per hour (goodput) at a machine-checked quality bar instead of tokens/s` | **K3 ok** — совпадает с docstring файла (задачи, тулы, проверки, goodput). |
| 3 | `It attaches to a server that is already running and starts no process of its own; the server URL is the only network client` | **K3/K4 частично.** Первая половина верна; «the server URL is the only network client» — не английский (имеется в виду «единственный сетевой адрес, к которому он ходит»). |
| 4 | `--self-test and --plan run offline (no server, no GPU, no network), which is what a CI target can use` | **K3 частично.** Офлайн — верно (`--self-test` без сервера), но в diff нет ни одного файла CI, так что «can use» — план, а не факт. |
| 5 | `This is our harness and our task mix, so it is a candidate only: the shape matches bench/serving_suite.py, but the metric and the task set are ours` | **K3 ok** (`bench/serving_suite.py` есть в `df5f18d`), но «candidate only» не говорит, для чего кандидат: инструмент в репозитории, опция для upstream или PR на закрытие. |
| 6 | ни один флаг с дефолтом не назван | **K5 провал.** У инструмента всё — флаги: `--slots` 8, `--turns` 4, `--tasks` 0 (= слоты × число сидов), `--tool-wait` 1.0, `--token-len` 8000, `--timeout` 300. Без них непонятно, какую нагрузку он создаёт по умолчанию. |
| 7 | `--self-test` назван | **K6 ok** — единственное сообщение из шести, где тест назван (офлайн-прогон проверок и учёта). |
| 8 | 11 строк тела (в норме), 7 строк > 72 | **K7 частично:** длина ok, ширина нет. |

### 7.3 Переписанное сообщение

```text
bench: add a coding-agent load harness

- bench/agentload.py plays --slots (8) agents, each a --turns (4)
  conversation with --tool-wait (1.0 s) of simulated tool latency,
  and reports solved tasks per hour at a machine-checked bar.
- checks are pure functions of (seed, turn): exact-answer,
  json-schema, edit, arithmetic and regex, multiturn; no judge.
- it attaches to a running server (--url) and starts no process,
  no GPU and no network of its own.
- --self-test and --plan run offline and cover checks, retries,
  timeouts and aggregation: that is the CI entry point. Nothing
  wires it in yet.
- shape follows bench/serving_suite.py; the task mix and the metric
  are ours (PR-PLAN.md §PR-6), so it is a candidate only.
```

---

## 8. Итог

1. **Переписать нужно 6 из 6.** Ни одно сообщение не проходит K2 (нет имени арма или секции docs), пять из шести — K6
   (тесты не названы), все шесть — K7 (14/14/10/12/12/7 строк шире 72 колонок; 18–20 строк тела у PR-1 и PR-2).
2. **Худшее — PR-4 (`53c0067`).** Фраза `A second check requires the drafts a step wrote to equal the drafts its plan
   carries` описывает проверку, которой в ветке нет: `fg_width_check()` вызывается только из юнит-теста, его боевой
   call site — `Worker::dfl_batch` в `flash_dfl.cuh`, а этого файла в PR нет (`GUARDS.md` §3.4). Плюс `An MTP acceptance
   cannot mask a dead DFlash2 window` про драфтер, которого в upstream-дереве не существует. Второе место — PR-2:
   «28 из 64 строк, и fit() резал длинные сегменты» — 28 это уже результат нового `cap()`, а старый давал 55 на сегмент
   (110 → 64), то есть предложение опровергает само себя.
3. **Самый частый паттерн:** тело написано для того, кто уже читал docs/ форка, — числа есть, а привязки нет: 0 из 6
   называют арм или секцию, зато в тексте живут «the fork measured with», «now, not 1», «our harness», «review PPB F4».
   Отсюда же следствие: 5 из 6 не упоминают тесты, которые сами же добавляют.
4. **Что не является проблемой:** тональность. Ни «significant», ни «great», ни эмодзи, ни `Co-authored-by`, ни хвостовых
   пробелов; числа, где они есть, сходятся с `docs/W64.md` (сверены пересчётом: +4.4 %, −11.9 %, −17.2 %, −0.71 %,
   +1.18 %; 993.8→938.2 = −5.59 %; 751.3→777.0 = +3.41 %).
5. **Что стоит поправить в коде/доках, а не в сообщении:** `flash_guards.h` (комментарий «stops the process» против
   фактического warn-дефолта), `GUARDS.md` §5 (default 32 против 0 в коде), `PR-DESCRIPTIONS.md` (burst 2130 против
   2071.0 в `W64` §8.14), `EVROWS2.md` §5.4 (per-launch `row_ceiling` как per-segment потолок — открытый вопрос PR-2).

