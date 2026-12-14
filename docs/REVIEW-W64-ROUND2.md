# REVIEW-W64-ROUND2 — независимый второй проход по широкому-64 после ночных фиксов

Ревьюер: независимый субагент (не автор ветки). Дата: 2026-12-14, ветка `feat/w64-pp`, HEAD = 6b4c232.
База: `git log --oneline 68e7021..HEAD` = 36 коммитов; `git diff 68e7021..HEAD --stat -- src/` = 10 файлов, +700/−111.

Задача этого прохода — не перечислять исправленное, а искать, что ещё не так.

## 0. Что читалось и важное расхождение с брифом

Прочитан целиком диф `src/` (1491 строка), плюс полные тексты затронутых мест в
`flash.cu`, `flash.h`, `flash_batch.cuh`, `flash_kernels.cuh`, `flash_capi.cpp`,
`flash_pp.cpp`, `flash_dfl.cuh`, `lk_budget.h`, и выборочно `gemv.cu`, `model.h`,
`model.cpp`, `comm.cu`, `ar_fused.cuh`, `flash_seq.cu`, `skinny.cu`, `kernels/ops.cu`.

**Расхождение №1 (важно для остального чтения): `src/kernels/gemv.cu` и `src/model.cpp`
ветка НЕ трогала.**
```
$ git diff 68e7021..HEAD --stat -- src/kernels/gemv.cu src/model.cpp src/kernels/gemv.cuh
(пусто)
```
При этом именно в них живёт переключение «строка → другой GEMM» (`QE_DEC_GEMM`, см. Р-4):
`MAXM` вырос 32→64, а порог остался 33. То есть самая вероятная причина «второго потолка»
не в дифе ветки, а в коде, который ветка сделала достижимым и не перечитала.

## 1. Блокер

### Б-1. Приёмка mode-B пишет до 127 int в слот шириной 64 → перезапись чужого слота и мусор в `cnt`

`src/flash/flash_capi.cpp:855-858` (в `FE::ppb_apply`):
```cpp
        if (out) {
            for (size_t i = 0; i < t.toks.size(); i++) out[i] = t.toks[i];
            *cnt = (int)t.toks.size();
        } else {
```
Куда это пишется — `src/flash/flash_capi.cpp:8050`:
```cpp
            e->ppb_apply(run[j], t, out + i * 64, &cnt[i]);
```
Шаг на слот в публичном API — ровно 64 int, и это записано в новом же месте
(`src/flash/flash.h:174`):
```cpp
constexpr int kMaxStepOut = 64;
```
Тот же файл в других ветках это соблюдает: `flash_capi.cpp:8041`
`cnt[i] = std::min<int>(64, q.ppb_out.size());` и `flash_capi.cpp:8518`
`std::min(64, std::max(0, c[k]))` при дедупликации слотов. А здесь — нет.

Почему `t.toks` вообще может быть больше 64: ветка подняла буфер ступени с 64 до 128 в двух местах —
`src/lk_budget.h:266`:
```cpp
    if ((int)b.steps.size() >= b.ahead || (int)b.toks.size() + nr > 128) {
```
и `src/flash/flash_capi.cpp:8093`:
```cpp
        return !eos && rem[j] != 0 && (int)steps[j].size() < rmax[j] && (int)toks[j].size() + kb + 1 <= 128;  // [w64]
```
`bg_take` отдаёт накопленное целиком (`src/flash/flash_pp.cpp:1056` `t.toks.swap(b.toks);`).
При `ahead = 4` (по умолчанию, `flash_capi.cpp:7979`) и плане 17 строк парк наступает на 4 шагах,
т.е. до 4×17 = 68 токенов; при плане 44 строки — уже 88 на втором шаге.

Следствия:
1. запись на 4…63 int за границу 64-интового региона слота;
2. для последнего слота в вызове — за границу массива `out` вызывающего;
3. `cnt[i] > 64` нарушает контракт API: сервер прочитает как «свои» токены соседнего слота.

Достижимость (явно, с оговоркой): нужен mode-B (`FLASH_PAR=pp` + персистентный декод) вместе с
`FLASH_PP_LOOKUP=1` — это ровно те arms, которыми ветка мерила (`bench/w64/conc.sh`,
`bench/w64/crash_repro.sh`: `FLASH_PP_LOOKUP=1 ... FLASH_BLK_LMAX=16`, `FLASH_PP_LAYERS=23,17`,
`FLASH_MAX_SEQS=4`) — и отставание серверного потока на ≥2 широких шага. На дефолтах
(`FLASH_PP_LOOKUP=0`, строк ≤ k+1 ≤ 9) недостижимо. Почему не поймали: приёмка почти всегда
происходит после каждого шага, поэтому `t.toks` обычно = один шаг; на копирующих фикстурах
с высоким accept это ровно граница.

Патч (одна строка + перенос остатка в уже существующий `q.ppb_out`):
```cpp
        if (out) {
            const int c = std::min<int>(kMaxStepOut, (int)t.toks.size());
            memcpy(out, t.toks.data(), (size_t)c * sizeof(int));
            *cnt = c;
            if ((size_t)c < t.toks.size()) q.ppb_out.insert(q.ppb_out.end(), t.toks.begin() + c, t.toks.end());
        } else {
```
и вернуть оба `128` → `kMaxStepOut` (`lk_budget.h:266`, `flash_capi.cpp:8093`).

## 2. Риски

### Р-1. `ahmax` и граница в `cont` считают «простую» строку, а не запланированную

`src/flash/flash_capi.cpp:7979-7980`:
```cpp
        static const int AH = std::max(1, env_int("FLASH_PPB_AHEAD", 4));
        const int ahmax = std::max(1, std::min(AH, 64 / (kb + 1) - 1));
```
Инвариант «`ahead × (k+1) ≤ 64`» верен только для простого шага: при `kb = 2` он даёт 4 независимо
от того, что план сегмента — 44 строки (4×44 = 176 > 64). То же в `cont` (`8093`): `+ kb + 1`,
хотя шаг несёт `rows[j]`. Это и есть корень Б-1: ширину приёмки надо считать по строкам плана.
Патч: `const int ahmax = std::max(1, std::min(AH, kMaxStepOut / std::max(kb + 1, plan_rows) - 1));`
и в `cont` заменить `kb + 1` на `std::max(kb + 1, rows_for_this_step)`.

### Р-2. `FLASH_HC_DEC_MAX` по умолчанию = `MAXM` молча сменил алгоритм decode-HC для 33..64 строк

`src/flash/flash.cu:7029-7033`:
```cpp
    static const int hc_dec_max = env_int("FLASH_HC_DEC_MAX", MAXM);  // [w64] experiment: decode-HC row ceiling
    const bool hcs = hcs_ && w.uq && m <= hc_dec_max;  // split decode HC down: the pending residual update is fused in
```
До ветки условие было `m <= MAXM` при `MAXM = 32`, т.е. 33..64 строк шли в staged-путь
`FLASH_HCPF=2` (`flash.cu:7042`). Теперь 33..64 идут в split-путь `k_hcd_s`/`k_hcd_x`
(`hcs_` по умолчанию 1), который выше 32 строк до ветки не запускался никогда.
При этом 6b4c232 прямо отзывает гипотезу («the decode HC path is clean for NT>=6 … rules out the
earlier hypothesis»), т.е. флаг остался без хозяина, а поведенческое изменение — осталось.
Плюс `if (!hcs && (m > MAXM || !fuse || !R2_)) flush_y(m);` (`flash.cu:7041`) теперь содержит
мёртвый дизъюнкт: `m > MAXM` не может быть истиной.
Патч: `env_int("FLASH_HC_DEC_MAX", 32)` (вернуть допредветочный путь для 33..64, пока кто-то не
сравнит оба на одном m) и убрать `m > MAXM` из условия `flush_y`.

### Р-3. `FLASH_LK_COST` на TP-пути не может работать: ширина залипает на 8

Мотив политики читает `q.blk_acc` (`src/flash/flash_capi.cpp:8328-8332`):
```cpp
        if (mq.cuse >= 0 && q.blk_acc > 0) {  // score the width the last long step actually ran
            const float util = (float)q.blk_acc / (10.71f + 0.424f * (float)(mq.cuse_rows + 1));
```
Но `blk_acc` выставляется только в конвейерных путях — `flash_capi.cpp:839` (`ppb_apply`) и
`:8141` (`ppb_step`). `brows()` — это TP-путь (`qe_step_batch`/`bahead`), там `blk_acc` всегда 0,
значит `cutil[]` остаётся −1, `best` = 0, `cand[0] = 8`: 4 шага из 5 планируют 8 драфтов и каждый
пятый щупает 16 — «бандит» не выбирает, а прибивает ширину к 8.
Патч: рядом с `q.blk_last = lkrows ? glim[j] : 0;` (`flash_capi.cpp:8257`) добавить
`q.blk_acc = lkrows ? cnt[i] - 1 : 0;`.

### Р-4. `QE_DEC_GEMM = 33` + `MAXM = 64`: шаг 33..64 строк уводит все W4-слои в prefill-GEMM

`src/model.h:789-793`:
```cpp
    static int dec_gemm_min() {
        static const int v = env_int("QE_DEC_GEMM", 33);
        ...
    bool dec_gemm_rows(int m) const { return dec_gemm_min() > 0 && m >= dec_gemm_min() && rows_cap_ > kMaxGemvW4Tokens; }
```
`rows_cap_` становится 64 на батч-шаге (`src/model.cpp:2282, 2415, 2529`:
`RowsCap cap_guard(rows_cap_, kMaxBatchRows);  // batched step: up to 64 rows on the decode kernels`).
Оба файла вне дифа ветки, но именно ветка сделала 33..64 строки достижимыми, и теперь число строк
выбирает другой GEMM с другим порядком fp32-суммирования. Доки ветки сами называют эту границу
подозреваемой по второму потолку (b550db4), а 6b4c232 меряет 49-row parity 0/4 на дефолтах.
Патч: в любом wide-arm `QE_DEC_GEMM=0` (или `MAXM + 1`), либо в `Worker::body`
`CHECK(!in_batch_ || !dec_gemm_rows(m), "a batched step must not change the GEMM (QE_DEC_GEMM=0)")`.

### Р-5. Лекарство от >45 строк и широкие строки взаимно исключаются в негрупповом MoE

`src/flash/flash.cu:8551`:
```cpp
        else CHECK(false, "FLASH_MOE_DN_FX handles at most 32 rows (m = %d): the fixed-point down-projection is an", m);
```
`dn_fx_` включается `FLASH_MOE_DN_FX=1` ИЛИ `FLASH_ATTN_CHUNK=1` (`flash.cu:3517`), т.е. ровно то,
что 6b4c232 рекомендует для бит-идентичности на 49 строках. Но при `FLASH_MOE_G=0`/`FLASH_ROUTE=2`
(негрупповой MoE) шаг >32 строк убивает процесс. Т.е. документированный способ получить корректные
широкие строки в этом режиме маршрутизации недоступен, и сообщение к тому же обрезано на полуслове.
Патч: либо достроить лестницу `k_moe_dn<5..8, true>` под `NT_LAUNCH`, либо в тексте CHECK добавить
«…and grouped routing (FLASH_MOE_G=1) is required above 32 rows».

### Р-6. `g_rows_min = MAXM + 1` уехал 33 → 65: хвостовые чанки prefill 33..64 строк сменили ядро

`src/flash/flash.cu:451`:
```cpp
static const int g_rows_min = env_int("FLASH_ROWS_GEMV", MAXM + 1);  // 0: off
```
Порог `m >= g_rows_min` (строки 454 и 470) выбирает row-GEMM (`k_rows_gemm`/`k_rows_gemv`) вместо
`gemv_w16`/`gemv_w8`. При `MAXM = 32` порог был 33, при 64 стал 65, поэтому чанк prefill длиной
33..64 строки (последний чанк промпта длиной ~2048+40) теперь идёт другим ядром с другим порядком
суммирования. На батч-шаги это не влияет (они и раньше были ниже порога), на хвост промпта — влияет,
и ни один из 30/30 юнит-тестов и 19/19 python-gate этого не видит.
Патч: отвязать от MAXM — `env_int("FLASH_ROWS_GEMV", 33)`.

## 3. Замечания

### З-1. `lookup_match()` теперь возвращает id токена-драфта
`src/flash/flash_kernels.cuh:7354-7356`:
```cpp
    out[31] = s;  // raw match length (statistics / policy tuning)
    for (int i = 0; i < L; i++) {
        lk[1 + i] = hd[j + 1 + i];
        if (i < 31) out[1 + i] = hd[j + 1 + i];  // [w64] the host copy holds 32 words: the match length lives at out[31]
```
При `L ≥ 31` (а это `FLASH_BLK_LMAX ≥ 31` — так ходят `bench/w64/ladder31.sh` и `e2_ev_a2`) `i = 30`
пишет `out[31]` и затирает длину совпадения; `flash.h:1048 lookup_match()` читает именно её, а
`flash_main.cpp:1670` её печатает. Влияние — только лог/телеметрия (потребитель один).
Патч: `if (i < 30) out[1 + i] = hd[j + 1 + i];`.

### З-2. `k_lk_agree` на 128 потоков теряет счётчик расхождений для слов ≥ 32
`src/flash/flash.cu:12474-12483`:
```cpp
    if (__any_sync(0xffffffffu, d) && i == 0) atomicAdd(diff, 1u);
```
При 32 потоках это был весь блок; при 128 `i == 0` истинно только в нулевом варпе, поэтому
расхождение в словах 32..64 не считается. Сами значения по-прежнему унифицируются
(`lk[i] = (int)v0` пишут все нити), т.е. это потеря телеметрии `lkdiff_` — того самого счётчика,
которым, судя по комментарию, ловили реальный hang декода.
Патч: `if (__any_sync(0xffffffffu, d) && (threadIdx.x & 31) == 0) atomicAdd(diff, 1u);`.

### З-3. `lkb::batch_width` и `lkb::batch_seg_rows` — мёртвый код
`src/lk_budget.h:183` и `:207` не имеют ни одного вызова в `src/` (проверено грепом по
`*.cpp/*.cu/*.cuh/*.h`): движок использует `lkb::alloc_rows` + `lkb::row_ceiling` в
`flash_pp.cpp` напрямую. Комментарий «batch_seg_rows does it for you» неверен, а юнит-тесты
покрывают именно те две функции, которых нет на пути исполнения.
Патч: либо вызвать `batch_seg_rows` из `bg_task` вместо ручной сборки, либо удалить обе и оставить тест
на `alloc_rows`.

### З-4. Клэмп приёмки на 64 токена недостижим
`src/flash/flash_batch.cuh:335`:
```cpp
    if (a > kMaxStepOut - 1) a = kMaxStepOut - 1;
```
`a ≤ kl = min(srow[s+1] - r0 - 1, lim[s]) ≤ rows - 1 ≤ 63`, т.е. условие никогда не истинно. Вреда нет,
но это выглядит как страховка, на которую кто-то потом положится.
Патч: заменить на `static_assert(MAXM <= kMaxStepOut, ...)` рядом с определением констант.

### З-5. Расхождение документации и констант о строках
- `src/common.h:9`: `constexpr int kMaxBatchRows = 64;  // ... [w64] one verify forward of 1 anchor + 64 drafts` — 1+64 = 65 > 64; при `MAXM = 64` драфтов максимум 63.
- `src/flash/flash_seq.cu:341-343`: «the group planner keeps it inside 32 for the slot counts we run» — планировщик теперь держит внутри 64.
- `src/flash/flash.cu:7448-7454` (`idx_local_threads`): комментарий «1024 for … launches of <= 32 rows», а код — `rows > MAXM`, т.е. 1024 теперь и для 33..64 строк (поведение изменилось, комментарий — нет).
Поведения не меняют, но именно на такие комментарии опирается следующий аудит.

### З-6. `FLASH_DFLASH_PP` читается на горячем пути и защёлкивается в двух местах по-разному
`src/flash/flash_batch.cuh:799-800`: `static const bool dfl_pp_on = env_int("FLASH_DFLASH_PP", 0) != 0;` и
`static const bool dfl_in_graph = env_int("FLASH_DFLASH_PP", 0) == 1;` — против
`flash_capi.cpp` (`const int dfl_ppv = env_int("FLASH_DFLASH_PP", 0);` в `batch_launch`, т.е. getenv на
каждый шаг). Второе сделать `static const`.

### З-7. `FLASH_DFLASH_DEBUG=1` делает синхронный D2H внутри захватываемого графа
`src/flash/flash_dfl.cuh:1114-1121` (`dfl_ctx`):
```cpp
    if (env_int("FLASH_DFLASH_DEBUG", 0)) {
        static int nctx = 0;
        if (++nctx <= 4) {
            int p0 = -1;
            CUDA_CHECK(cudaMemcpy(&p0, pos, 4, cudaMemcpyDeviceToHost));
```
`dfl_ctx` вызывается из `dfl_batch` (`flash_batch.cuh:819`), а тот — из `batch_body`, т.е. внутри
захвата графа; синхронная копия в захватываемом потоке — `cudaErrorStreamCaptureUnsupported`, и гейт
`<= 4` гарантирует, что попадут именно первые (захватываемые) вызовы.
Патч: `cudaMemcpyAsync` + чтение после синка вне захвата, либо печать только из `dfl_next`.

## 4. Мёртвые и инертные флаги (проверено: определение + все чтения)

| Флаг | Статус | Почему |
|---|---|---|
| `FLASH_LK_COST` | **мёртвый на TP** | читается (`flash_capi.cpp:8318`), но единственный мотив `q.blk_acc` выставляется только в конвейерных путях (`:839`, `:8141`) — на TP-пути политика залипает на 8 (Р-3) |
| `FLASH_HC_DEC_MAX` | **вестиж** | читается (`flash.cu:7029`), но его дефолт `MAXM` воспроизводит допредветочное условие, а гипотеза, ради которой он вводился, отозвана в 6b4c232; больше его никто не читает |
| `FLASH_LK_WDEF` | инертный | читается (`flash_capi.cpp:8320`), но используется только внутри `lkb::aimd_width`, которая вызывается только при `FLASH_LK_AIMD=1` (дефолт 0) |
| `FLASH_LK_WMIN` | инертный | то же (`aimd` и дефолт `wmin` для `wmax`/`wdef`) |
| `FLASH_LK_WMAX` / `FLASH_LK_WMIN2` | живые, но только при `FLASH_LK_EMA=1` | читаются в `brows()`, ветка `ema_on` |
| `FLASH_LK_AIMD`, `FLASH_LK_EMA` | живые, дефолт 0 | читаются, доходят до `L` |
| `FLASH_PPB_EVROWS` / `FLASH_PPB_EVCEIL` | живые, дефолт 0 | `flash_pp.cpp:1181-1220`; требуют `g.cur.size() > 1`, т.е. `FLASH_PPB_GROUPS > 1` |
| `FLASH_DFLASH_PP` | живой | см. З-6 |
| `FLASH_DFLASH_DEBUG` | живой, debug-only | см. З-7 |

Плюс мёртвые **функции** (не флаги): `lkb::batch_width`, `lkb::batch_seg_rows` (З-3).

## 5. Некорректные/опасные дефолты

1. **`MAXM = 64` без `FLASH_MOE_DN_FX`/`FLASH_ATTN_CHUNK`.** Широкий шаг считается, но не
   бит-идентичен узкому: 6b4c232 меряет 49-row parity 0/4 на дефолтах и 2/4 при любом из двух флагов.
   Пока оба выключены, «ширину» нельзя считать корректной выше ~44 строк. Дефолт, который был бы
   честным: разрешать план >32 строк только при обоих флагах, иначе `CHECK` в `brows()`/`seg_rows`
   с текстом «a wide plan needs FLASH_ATTN_CHUNK=1 and FLASH_MOE_DN_FX=1».
2. **`QE_DEC_GEMM = 33`** (`model.h:790`) — порог числа строк, который теперь попадает внутрь
   `[1, MAXM]`; должен быть 0 или `MAXM + 1` (Р-4).
3. **`FLASH_HC_DEC_MAX = MAXM`** — должен быть 32, пока оба пути не сравнены (Р-2).
4. **`FLASH_PPB_AHEAD = 4`** вместе с `ahmax = 64/(kb+1)-1` — цена считается по простой строке, а не
   по плану; дефолт должен выводиться из `kMaxStepOut` и `rows` (Р-1, корень Б-1).
5. **`FLASH_ROWS_GEMV = MAXM + 1`** (`flash.cu:451`) — порог, привязанный к MAXM, уехал 33→65 и сменил
   ядро хвоста prefill (Р-6).

## 6. Сайзинг: что следует за MAXM, а что нет

Следует за MAXM (проверено, ок): `svt_` (`flash_seq.cu:313`), `rpos_/rbase_/rslot_/bvt_/bpn_/bacc_` (`:328`),
`bdr_` (`:330`, MAXM²), `bseg_d_/bseg_h_` (`kBsegWords = 6*MAXM+2`, `flash.h:1505`),
`bem_h_` (`MAXM*(MAXM+2)`), `rjb_` (`:327`), `lk_` (`kLkWords`), `lkall_` (`ngpu*kLkWords`),
`nfr_h_` (MAXM*4 B = один unsigned на строку), `hcp_`, `jw_/acth_/jrow_` (`maxjob_*MAXM`),
`logits_/pairs_/cpairs_/cand_/motok_/vtok_/dr_`, `attn_all_`, `pp_din_/pp_dout_`,
`dec_.rows = MAXM`, `conv_pend/rec_pend/ple_pend` (по MAXP), `em_/em_h_` (`EM_WORDS`, причём
32-словный host-хвост под lookup-статистику согласован с `k_lk_emit`), `dn_g_smem<FX,WF>` для всех
8 инстанцирований (при 64 строках FX = 64 КиБ, opt-in через `cudaFuncSetAttribute`).

Не следует за MAXM (латентный риск, сегодня не достижим):
- `src/flash/flash.cu:1398` `ctr_.ready = (unsigned*)dalloc(4096 * 4)` — жёсткие 4096 слов, а
  fused-AR скретч `ar_fused.cuh:63-65` живёт по смещениям `3072`/`3199`/`3200` и требует
  `3200 + kMaxBatchRows*24 = 4736` слов при 64 строках (при 32 — 3968, ровно впритык). Спасает
  только гейт `fz_allowed()` (`flash.cu:7172`: `m <= 8`, `FLASH_FZAR != 0`, дефолт 0). Если
  когда-нибудь поднимут `m` для fused-AR — запись на 640 слов (2.5 КиБ) за буфер.
  Патч: `dalloc((3200 + kMaxBatchRows * 24) * 4)`.
- `src/flash/flash_seq.cu:341` комментарий про «inside 32» — см. З-5.

## 7. Что ветка сломала/изменила, а тесты молчат (30/30 unit, 19/19 gate)

1. **Приёмка mode-B > 64 токенов** (Б-1): ни один юнит-тест не доходит до `ppb_apply` (это живой
   движок с конвейером), python-gate ходит через `qe_step_batch` без mode-B.
2. **`FLASH_PPB_EVROWS`** (`alloc_rows`): реализовано и покрыто юнит-тестом `lk_budget_unit.cpp`, но
   сама ветка `bg_task` (пере-выделение строк по цене) не покрыта ничем и по дефолту выключена — т.е.
   протестирована ровно та функция, которая на пути исполнения отсутствует, и не протестирован путь,
   который её вызывает.
3. **Негрупповой MoE на >32 строках** (`CHECK(nt <= 4)`, `CHECK(false, ...)`): abort, который никто не
   воспроизводит; оба места — новые точки смерти процесса.
4. **Хвост prefill 33..64 строк** после смены `g_rows_min` (Р-6): `tests/check_decgemm_rows.py`
   проверяет соседнее (dec-gemm строки), но не это.
5. **33..64 строки в decode-HC** (Р-2): два пути (`hcs` split и `FLASH_HCPF=2`) никогда не сравнивались
   на одинаковом m — а именно этот диапазон теперь идёт новым путём.
6. **`dn_g_attrs` на второй карте** (`flash.cu:2659-2673`): защёлка `done[dev]` верная, устройство к
   моменту вызова уже текущее (`alloc_state` → `cudaSetDevice(dev_)` в `flash.cu:3042` до `alloc_full`
   в `:3346`), но кернел-атрибут на второй GPU ничем не проверяется: ошибка проявится только на первом
   FX-шаге 64 строк в проде.
7. **План 63 драфта** (`q.dr_n = std::min(MAXM - 1, ...)`, `flash_capi.cpp:8281`): размерность `vtok_`
   согласована, но ни один фикстур не заказывает >43 драфтов.

## 8. Проверено и в порядке (не переаудировать)

- `NT_LAUNCH` (`flash.cu:405-416`) — лестница до `KERNEL<8>`, все 8 вызовов (k_hcd_s, k_hcd_x, k_hcu,
  k_hcd, k_moe_gu, k_moe_dn) теперь покрывают 64 строки; ограничения `k_hcd/k_hcu` — регистровые
  (`act[NT]`, `acc[NT][4]`), не shared, т.е. 33..64 строки компилируются и запускаются.
- `k_jobs`/`k_jobs_p` (`flash_kernels.cuh:5900+`): страйд-цикл по `m*TOPK` + двухпроходный ballot по
  32 строки; `jrow[j*(MAXM+1)+1+pos]` (pos ≤ 63 → индекс 64 < 65) и `jw[j*MAXM+pos]` — в границах;
  `static_assert(MAXM <= 64)` стоит на месте.
- `k_moe_dn_g` (динамический shared): размеры `8*MAXM*16*Acc` (32 КиБ float / 64 КиБ FX), все 8
  `(FX, WF)` инстанцирований регистрируются в `dn_g_attrs`, вызов из `alloc_full` при уже
  установленном устройстве; `extern __shared__ long long` выровнен под оба типа.
- `k_argmax_conf_final<<<1, m > 32 ? 64 : 32>>>` (`flash.cu:9216`) — по одной нити на строку, без
  warp-примитивов, `cpairs_all_` = `ngpu*MAXM*4`; `ops.cu:2492` уже был таким.
- `k_vtok_lk` (страйд-цикл), `k_next_b`/`k_bmeta` (`MAXM` потоков вместо 32), `k_lk_scan`/
  `k_lk_scan_c`/`k_lk_emit` (`while (s < 64)` — это длина совпадения, а не строки: ок),
  `lk_lmax_ ≤ MAXP-1 = 63`, `lk_` = `kLkWords` = 65 слов.
- `gemv_w16`/`gemv_w16h` (`gemv.cu:2006, 2028`) и `gemv_w4` (`:1967`) — разбиение 33..64 на два
  вызова по 32 строки, покрытие `m ≤ kMaxBatchRows` есть; `gemv_w8_ks` (`:1664`) по-прежнему
  `m ≤ 32`, но его единственный вызов теперь защищён `m <= 32` (`flash.cu:8461`).
- `bapply` (`flash_capi.cpp:8224+`): `m = c[j] ≤ 64` (клэмп `k_accept_b`), пишет `out[i*64 + t]`
  для `t < m` — в границах; `q.dr` ≤ MAXM−1; нф-маска 64-битная с корректной защитой
  `lims+1 >= 64 ? ~0ull : ...` и `r0 < 64`.
- `take_nf`/`put_nf`/`nf_check` → `unsigned long long`, формат `0x%llx` согласован с аргументом,
  `1ull << r` при r ≤ 63 — без UB; `nfr_h_` = один unsigned на строку (MAXM*4 байт — верно, а не
  «MAXM unsigned» с ошибкой в 4 раза).
- `ppb_step`/`srv_decode`/`bg_task` — нф-маски переведены на 64 бита целиком (`off < 64`,
  `lm[i]+1 >= 64`), масштабирование `g.out(n*64)` на шаг ≤ 64 токена корректно (проблема только в
  многошаговой приёмке, Б-1).
- `alloc_rows` (`lk_budget.h:303`): `sum(out) ≤ maxm` по построению, доли по ценности + water-fill,
  `room[i] ≤ hi - base`, `wsum == 0` → простой план; вызывается только из `FLASH_PPB_EVROWS`.
- `cap()` (`lk_budget.h:72`) — новая честная доля: `n*(share+1) ≤ maxm`, `rest ≤ maxm-…`;
  `brows()` после неё всё равно клампится `draft_rows`, а групповой `fit()` остаётся backstop.
- `IDX_TAIL = 128` (`flash.h:141`): кольцо индексатора и `ik_tail` в `kv_arrays`
  (`flash_seq.cu:129`, `flash.cu:2690`) масштабируются вместе; `IDX_TAIL >= IDX_R` static_assert жив.
- `kMaxSlots = 32` — действительно слоты (не строки): `k_accept_b`/`k_next_b`/`k_draft0_b` идут
  `<<<1, 32>>>` при `nseg ≤ 32`, `bdr_` = MAXM², `qe_step_batch` CHECK `n ≤ MAXM` — согласовано.
- `FLASH_DFLASH_PP`/`dfl_batch`: `kd = min(m-1, 7)`, `dfl_block` пишет `tok[1..7]`, `k_dfl_next_b`
  с `svt_[slot][MAXM+1]` — в границах; `dfl_dbg` за гейтом `<= 8` вызовов.
- Сайзинг `MAXP` 17→64: `conv_pend/rec_pend/ple_pend` и ping-pong `k_dn_rec_d` выросли 3.76×
  (`flash.cu:3350-3355`), но это per-rank срезы (`vl = p_.v1 - p_.v0`, `ch`, `RW`) — масштаб МБ,
  не ГБ; `PpEngine(std::max(maxb, MAXP))` покрывает 64 строки.

## 9. Неуверенность / что проверить руками

- **Б-1**: достижимость зависит от отставания серверного потока на ≥2 шага в mode-B. Я вывел её из
  кода (`ahead=4`, парк на `>128`, шаг ≤64 токена), но не воспроизвёл на железе. Даже если на
  практике `t.toks` редко превышает 64, контракт API нарушен и запас 127−64 = 63 int.
- **Р-4**: я не проверял, действительно ли `RowsCap` поднимает `rows_cap_` именно на тех путях, где
  идут 33..64 строки (`model.cpp:2282/2415/2529` — три разных места); стоит один раз напечатать
  `dec_gemm_rows(m)` на 32 и 33 строках в одном прогоне.
- **Р-2**: не мерил, отличаются ли split-HC и HCPF-путь на 33..64 строках численно; возможно, они
  бит-идентичны по построению (тогда это только вопрос мёртвого кода и дефолта).
- **Р-6**: не мерил, ловится ли смена ядра на хвосте prefill воротами 19/19 (зависит от длин промптов
  в gate). Требует одного прогона с промптом ровно 2048+k, k ∈ [33, 64].
- `FLASH_MOE_DN_FX=1` + 49 строк на **групповом** пути (`k_moe_dn_g<true>`, 64 КиБ) пройдёт без
  abort — я это вывел из порядка ветвлений (`flash.cu:8500-8506`: grouped → return до CHECK), но не
  запускал; именно это сочетание и есть проверка «широкие строки + бит-инвариантность».

