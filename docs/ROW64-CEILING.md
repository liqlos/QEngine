# ROW64-CEILING: второй потолок после фикса NT_LAUNCH — что ломает 49 и 63 строки, когда 33 уже работает

Дата: 2026-12-14 ~01:10. Дерево `/data/qe-wt/mig230`, HEAD `1f85398` (+ этот файл). Только чтение `src/`; ничего
не запускалось (docker/GPU запрещены). Номера строк — по снимку HEAD `1f85398`. Метки: **[код]** — прочитано в
коде, **[вывод]** — логика по коду, **[замер]** — цитируется из `bench/w64/results/f_*.json` (это ровно те
прогоны, из которых собрана таблица лида в сообщении коммита `1f85398`).

## 0. Abstract (EN)

After the `NT_LAUNCH` ladder fix (32 -> 64 rows) the 33-row step is numerically identical to the 32-row one:
`f_w32.json` reproduces `f_w31.json` byte for byte on edit / edit2 / repeat (only `fresh` differs, and `fresh`
also differs between `f_w16` and `f_w31`, i.e. it is the arm-to-arm noise the 6/8 parity baseline is made of).
At 49 and 63 rows every copy-type reply leaves the reference at the **first wide step**, around emitted token ~96
(= ~64 + 32), and then continues coherently (an extra `rows`, a dropped `the`). That signature — one wrong token,
emitted as row 0..32 of the wide step, no cascade — says a *live* row's logits are wrong (the accept chain only
emits `otok`, so dead drafts cannot corrupt text; see R5). The row-ladder class is closed for the HC kernels
(verified below), and the biggest remaining switch at exactly **m >= 33** is `QE_DEC_GEMM` (default 33): it hands
every W4 matrix to the *prefill* `gemm_w4` instead of the decode `gemv_w4h`. The cheapest experiment is therefore
not a build: the same ladder with `QE_DEC_GEMM=0` plus a 41-row arm (`FLASH_BLK_LMAX=40`).


## 0.1 Замер 01:20 (лид): граница — между 41 и 49 строками, R1 отвергнут

Та же фикстура (PP 23/17, c=1, warm, --mtp-k 2, FLASH_BLK_Q=1), образ qengine:w64-row64; армы лежат в
bench/w64/results/d_*.json (прочитаны: тексты, tok/s, lkstats).

| арм | FLASH_BLK_LMAX | строк m | NT = ceil(m/8) | ток/с (agg) | текст против d_w31 |
|---|---|---|---|---|---|
| d_w31 | 31 | 32 | 4 | 525 / 486 | эталон: offered=248 accepted=248, accept 1.000, rows/step 32.00 |
| d_w40 | 40 | 41 | 6 | 430 / 448 | 4/4 identical: offered=160 accepted=122, accept 0.762, rows/step 22.00 |
| d_w48_def | 48 | 49 | 7 | 421 / 393 | 0/4, первое расхождение символ 337 (edit) / 335 (repeat) |
| d_w48_nodecgemm | 48 | 49 | 7 | 423 / 392 | 0/4, тот же символ 337 |
| d_w48_dec65 | 48 | 49 | 7 | 424 / 397 | 0/4, тот же символ 337 |

Что из этого следует [замер + вывод]:

1. QE_DEC_GEMM не при чём, но GEMV-семейство flash он не проверяет. QE_DEC_GEMM живёт только в
   model.cpp/model.h (mm4(), src/model.h:795-809) — это собственная модель QE-движка. Серверный путь
   (qengine) считает те же матрицы ВНУТРИ flash: flash_batch.cuh:541-566 (gemv_w4h(L.qkv4, ...),
   gemv_w8_rows(L.qkv, ...), gemv_w4h(L.dn_in, ...)), flash.cu:9171-9210 (head() -> gemv_w8), gdn_b ->
   gemv_w16(L.dn_ab, ...). Эти вызовы mm4() не проходят: на 49 строках при QE_DEC_GEMM=0 и =65 те же
   матрицы всё равно идут через gemv_w4h/gemv_w4hx/gemv_w8/gemv_w8s с NT = (m+7)/8 = 7. Отвергнут только
   gemm_w4.
2. Граница совпадает с шагом NT 6 -> 7 (41 -> 49 строк), а не с 48 строками: 41 строка уже требует 6
   тайлов и она чистая, значит потолка в 6 тайлов нет — меняется поведение на 7-м тайле.
3. Артефакты локальные: def step_1_1(rows, rows, limit=None) (лишний rows) в edit, def step_7_1(rows)
   (потерян , limit=None) в repeat — неверна одна строка в начале первого широкого шага, а не хвост.
   Значит виноват не ряд выше N не посчитан, а искажение logits одной из первых строк.

## 1. Что проверено и чисто (чтобы следующий агент не ходил сюда снова)

| узел | вердикт |
|---|---|
| `k_bmeta` | `<<<1, MAXM>>>` = 64 потока = 64 строки, `if (t >= srow[nseg]) return;` (`flash_batch.cuh:773`, `:20-30`) — потолка 32 нет |
| `k_accept_b` | `<<<1, 32>>>` — это 32 **сегмента** (`kMaxSlots = 32`, `flash.h:180`); `kl = min(srow[s+1]-r0-1, lim)`, `a <= kMaxStepOut-1 = 63` — от строк не зависит |
| `em`/bem_ | шаг `MAXM + 2 = 66`, `bem_h_ = MAXM * (MAXM + 2)` (`flash_seq.cu:334`), pick пишет `em[s*66 + MAXM + 1]` — ровно последнее слово строки |
| `svt_/vtok_/dr_/bdr_` | строка слота `MAXM + 1 = 65` слов; `k_lk_pick_b` пишет `v[1..L]`, `L <= lmax <= MAXP-1 = 63`; `bdr_ = MAXM*MAXM`, `bdr[j*MAXM + s]`, `j < k`; `dr_` — одиночный путь |
| `SPEC_ROW` (релей PP) | `MAXM + 7 = 71` = 65 токенов + svp + svh + pos + prev_m (`flash.h:1279`), копируется целиком |
| `IDX_TAIL` | `128` при `MAXP = 64`: `tails` пишутся на каждую строку (не только при `pos & 3 == 3`), пулинг читает `pos-0..3` — запас 128 - 4 - 63 = 61 |
| `iscore_/isel_` | `kIdxRows * lbc_`, где `kIdxRows = PFM` (`flash.h:1775-1777`) >= MAXM: на строку свой срез блоков |
| `k_hcd_x/k_hcd_s/k_hcd/k_hcu` | все границы строк выражаются через `NT`: `xs[8*NT]`, `tok = 8*j + ...` при `j < NT`, `XN = 8*NT*128`, `XIT = ceil(XN / (32*HCDX_TW))`, `HIT = ceil(8*NT*HV / 256)`; для NT = 5..8 `XIT/HIT` покрывают ровно `m*HV` (проверено арифметикой), epilogue-ы под `if (n0 < m)` |
| `k_moe_gu_g / k_moe_dn_g` (дефолт) | `sacc_a[warp*MAXM*16 + t*16 + c]` — аккумулятор **на строку**, финальная сумма по варпам в фиксированном порядке; финальный цикл `for (i < m*16)` |
| роутер | `k_route_f` — только `m <= 8` (гейт `L.router8.q && m <= 8 && (rv == 0 || rv == 5)`, `flash.cu:8447`), `k_topk_rows<<<m, NE>>>`, `k_jobs` — `for (q = e; q < m*TOPK; q += NE)` ([w64], `flash_kernels.cuh:5903`) |
| head | `argmax_final_kernel<<<1, m > 32 ? 64 : 32>>` (`ops.cu:2492`); h4r-путь `m <= kH4MaxRows = 64`, `h4_pick_kernel<<<1, 64>>>` |
| GEMV-сплит `m > 32` | `gemv_w8`: `32` + `m-32` двумя вызовами (`gemv.cu:1726-1729`), `gemv_w16`: то же (`:2009-2013`) — **строки 0..31 считаются тем же кодом и теми же аргументами при 33 и при 49** |

Вывод [вывод]: класс "строка выше 32 не посчитана" для batched decode-пути закрыт фиксом. Искать надо
переключение, которое срабатывает **внутри** 33..64 и не срабатывало на 33.

## 2. Ранжированные кандидаты


### R0 (поиск 48 строк / 6*8 — отрицательный результат, чтобы не искать снова)

Прочёсаны src/flash/*.cu, *.cuh, *.h, src/kernels/gemv*.cu по шаблонам m <= 48, m > 48, m >= 49, rows <= 48,
<= 48, == 48, < 49, 6 * 8, 6*8, [48], 48 *, MAXM - k (k=1..16), MAXM * 3 / 4, 3 * MAXM / 4, а также все
упоминания hcl2/HCL2B и w64-маркеры. Результат:

* ни одной строковой границы 48 нет; единственные 48 в коде — static_assert(sm3 <= 48 * 1024) (k_hcu_pf3,
  flash.cu:7018/:10808), attn_mma AM_SMEM (flash_dfl.cuh:309) и отладочные массивы [48][...] (bdump, rotrace);
* единственный MAXM - k во всём flash — MAXM - 1 (flash.cu:7587, k_possub для m > MAXM, т.е. prefill);
* HCL2B — это только prefetch L2 (flash.cu:7210-7233: prefetch_l2(next_hc_->fd.q, ...)), на корректность не влияет;
* следовательно гипотеза предела 48 строк (6 тайлов) кодом не подтверждается: 41 строка уже 6 тайлов и она
  чистая, а меняется на границе именно NT 6 -> 7 (R1b/R2). Проверяется одним прогоном (п.1 в разделе 3).
### R1 (ОТВЕРГНУТ замером 01:20). QE_DEC_GEMM = 33 / mm4() / gemm_w4

Гипотеза: на m >= 33 mm4() уводит W4-матрицы в prefill-gemm_w4. Замер: QE_DEC_GEMM=0 (689.7) и =65 (691.8)
на 49 строках дают тот же неверный текст 0/4, что и дефолт (691.3). Причина: QE_DEC_GEMM не действует на
flash-движок, который считает те же матрицы своими GEMV (flash_batch.cuh:541-566, flash.cu:9171-9210).
Раздел оставлен как запись, чтобы не проверять снова.

### R1b (новый главный). Шаблонные инстансы flash-GEMV: NT = 6 (41 строка) чисто, NT = 7 (49) грязно

Между чистыми 41 и грязными 49 строками меняется ровно один шаблонный параметр NT = (m+7)/8 — в трёх
семействах flash-движка, и ни одно из них на NT >= 7 не проверялось:

```c
// src/kernels/gemv.cu:1766-1769  (lm_head: pick_warps == 1, сплита m>32 нет, идут широкие инстансы)
if (ntiles == 5) gemv_w8s_kernel<5, WB, 1, 3><<<blocks, WB * 32, 0, st>>>(...);
else if (ntiles == 6) gemv_w8s_kernel<6, WB, 1, 2><<<blocks, WB * 32, 0, st>>>(...);
else if (ntiles == 7) gemv_w8s_kernel<7, WB, 1, 2><<<blocks, WB * 32, 0, st>>>(...);   // <-- 49 строк
else gemv_w8s_kernel<8, WB, 1, 2><<<blocks, WB * 32, 0, st>>>(...);
// src/kernels/gemv_x.cu:915-918  (W4: qkv / o / dn_in / dn_out / gate_up / down)
const int NT = (m + 7) / 8;
const int mode = mode_env >= 0 ? mode_env : m <= 32 ? 3 : tiles <= 320 ? 2 : 0;
```

Почему это лучший кандидат: это единственные ядра, чей инстанс меняется точно на границе 41 -> 49; они
считают логиты и выход микшера (ровно то, что делает неверным otok одной из первых строк); они не покрыты
замером QE_DEC_GEMM. Плюс gemv_w8s_kernel при ntiles <= 5 идёт с S = 3, а при 6..8 — с S = 2
(__shared__ uint4 xs[S][kStage], kStage = NT*128): 6 и 7 отличаются только размером массива — типичный
вид дефекта, когда NT=6 случайно работает, а NT=7 нет (край буфера / индексация).

Пробы (только env):
* QE_W8S=0 — lm_head уходит с gemv_w8s_kernel на gemv_w8p_kernel (другой код на те же строки);
* QE_W8_HOIST=1 — gemv_w8h_kernel (третья реализация того же);
* QE_W4HX_MODE=1 — W4 на gemv_w4hs_kernel (без кросс-блочной редукции), =2 — на gemv_w4hz,
  QE_W4HX_HALF=64 — режим 3 режет по 64 строки вместо 32 (gemv_x.cu:963-972);
* FLASH_ROWS_GEMV=9 FLASH_ROWS_GEMM=9 — gemv_w16_rows/gemv_w8_rows уходят в k_rows_gemv/k_rows_gemm
  (flash.cu:449-470), т.е. всё row-GEMV-семейство заменяется другим кодом одним env.

Вердикты: чинится QE_W8S/QE_W8_HOIST -> lm_head (gemv_w8s_kernel<7>); чинится QE_W4HX_MODE/HALF -> W4
(gemv_w4hx_kernel<7> / gemv_w4hz_kernel<7>); чинится FLASH_ROWS_GEMV -> широкий row-GEMV; не чинится
ни одна -> R2 (HC) и R3.

### R2. Верхние ступени NT_LAUNCH (NT = 7, 8) — не подтверждены, но и не отвергнуты

Ресурсы посчитаны и лимит не превышают (это отвергает догадку, что NT>=7 молча упирается в 48 КиБ).
Статическая smem ядер, КиБ, для Q35-сборки (LOWRANK = 256, HCD_ROWS = 272, HCDX_LD = 264):

| ядро | NT=5 | NT=6 | NT=7 | NT=8 |
|---|---|---|---|---|
| k_hcd_x (xs[8*NT][264] half) | 21.1 | 25.3 | 29.6 | 33.8 |
| k_hcu (hs[8*NT][264] + rinv[8*NT][4]) | 21.8 | 26.1 | 30.5 | 34.8 |
| k_hcd_s / k_hcd (red[8][NT][32][4] + red3[8][8*NT]) | 21.2 | 25.6 | 29.9 | 34.8 |

Все < 48 КиБ static; динамической smem у них нет, opt-in не нужен, тихо упасть запуск не может. Для
non-Q35 (LOWRANK = 320) максимум k_hcu<8> = 43.0 КиБ — тоже < 48.

Staging-циклы проверены симуляцией покрытия (XN/XIT/XC в k_hcd_x, HIT/HV в k_hcu): для NT = 5,6,7,8
каждая пара (строка, столбец) стагируется ровно один раз, дублей и дыр нет (NT=5: XIT 23 / XC 12; NT=6:
28 / 14; NT=7: 32 / 16; NT=8: 37 / 19; покрытие = 8*NT*128 элементов). Значит если HC и виноват, то не
staging, а эпилог и регистровый путь (acc[NT][4] и rr[NT][4] = 28..32 float при __launch_bounds__(256,1)
в k_hcu и (224,2) в k_hcd_x — спиллы, которые компилятор может разложить по-разному) и
k_hc_mid_dec<<<m,512>>>.

Проверка одной правкой: увести 41+ строк в prefill-ядра HC, которые циклятся по 8*NT-группам и берут любое C:

```c
// src/flash/flash.cu:7029 и :7041  (значения для пробы, не для боя)
const bool hcs = hcs_ && w.uq && m <= 40;     // было m <= MAXM
if (w.uq && m > 40) {                          // было m > MAXM
```

Если 49 строк после этого станут чистыми — место в decode-HC на NT=7; если нет — HC снят.



Фикс `1f85398` расширил лестницу до `KERNEL<8>` (`flash.cu:403-418`), но **измерен только NT = 5** (33 строки).
NT = 6 (41..48), 7 (49..56) и 8 (57..64) — инстансы, которых до фикса не существовало в сборке, и у них растут
ровно те величины, от которых зависит корректность staging:

```c
// flash_kernels.cuh:693  (k_hcd_x)
constexpr int XN = 8 * NT * 128, XIT = (XN + 32 * HCDX_TW - 1) / (32 * HCDX_TW), XC = (XIT + 1) / 2;
// flash_kernels.cuh:1010 (k_hcu)
constexpr int HV = LOWRANK / 8, HIT = (8 * NT * HV + 255) / 256;
```

Статическая smem `k_hcu<NT>` = `8*NT*(LOWRANK+8)*2` + `8*NT*HC*4`: NT=5 ~21.7 КиБ, NT=7 ~30.4 КиБ, NT=8 ~34.8 КиБ
(Q35, `LOWRANK = 256`); `k_hcd_x<8>` = 33.8 КиБ. Всё < 48 КиБ, запуск не падает — то есть ошибка была бы
**тихой**. Разница "33 чисто" / "49 грязно" может быть просто "NT=5 отлажен, NT=7 нет".

Проба (без кода): `FLASH_BLK_LMAX=40` (m = 41, NT = 6) и `FLASH_BLK_LMAX=48` (m = 49, NT = 7).
* 41 чисто, 49 грязно -> потолок "NT >= 7" (R2 или R1);
* 41 грязно -> потолок "NT >= 6", т.е. сама лестница, и править надо ядра HC (сравнить `k_hcd_x<5>` и `<6>` по
  `XN/XIT/XC`);
* 41 и 49 чисто, 57 грязно -> NT = 8 (`XC = 19`, `HIT = 10` — единственные нечётные).

Однострочный патч-зонд (печать вместо догадки): в `NT_LAUNCH` добавить
`if (getenv("FLASH_NT_DBG")) fprintf(stderr, "[nt] m=%d -> KERNEL<%d>\n", (m), nt_ > 8 ? 8 : nt_);` — на 33-строчном
шаге даст `nt=5` на каждый HC-вызов, на 49-строчном `nt=7`; по паре логов видно, что все сайты идут в одну ступень.

### R3 (настоящий дефект той же природы, сейчас спит). Фиксированная ветка MoE-down останавливается на 4 тайлах

`src/flash/flash.cu:8546-8552` — рядом с уже исправленным местом:

```c
    if (dn_fx_) {  // full batch invariance (FLASH_ATTN_CHUNK=1): fixed-point sums
        const int nt = (m + 7) / 8;
        if (nt == 1) k_moe_dn<1, true><<<...>>>(...);
        else if (nt == 2) k_moe_dn<2, true><<<...>>>(...);
        else if (nt == 3) k_moe_dn<3, true><<<...>>>(...);
        else k_moe_dn<4, true><<<...>>>(...);      // <-- m = 33..64 уходит в 32 строки
    }
```

Это буквально та же ошибка, что чинил `1f85398` (`k_moe_dn<NT>` держит `acc[NT][4]` и пишет только
`8*(NT-1)+7` строк), и она станет боевой в тот день, когда `FLASH_ATTN_CHUNK=1`/`FLASH_MOE_DN_FX=1` (те самые
md5-гейты) включат на широких шагах. В армах лида эти env не выставлены (`dn_fx_ = env_int("FLASH_MOE_DN_FX",
env_int("FLASH_ATTN_CHUNK", 0))`, `flash.cu:3517`), иначе 33 строки тоже были бы грязными — **поэтому это не
причина 49/63, но это следующий по важности пункт**.

Патч (7 строк): довести ветку до `<5..8>` или переписать через тот же макрос
(`NT_LAUNCH(m, k_moe_dn_wrap<true>, ...)`); контроль — `FLASH_MOE_DN_FX=1 FLASH_BLK_LMAX=48` и тот же паритет.

### R4 (ИСПРАВЛЕН в дереве). k_argmax_conf_final: было <<<1, 32>>> — в текущем дереве уже m > 32 ? 64 : 32

`src/flash/flash.cu:9214` (MTP draft head, `conf_head_`-ветка `head(m, out, true)`):

```c
k_argmax_conf_final<<<1, 32, 0, st_>>>(cpairs_all_, p_.ngpu, m, dst, dconf_);
```

а тело (`flash_kernels.cuh:7191-7193`) — ровно "поток на строку":

```c
__global__ void k_argmax_conf_final(const float* __restrict__ all, int ngpu, int m, int* __restrict__ tokens, float* __restrict__ conf) {
    const int mi = threadIdx.x;
    if (mi >= m) return;
```

Строки 32..63 не пишут ни `motok_`, ни `dconf_` — MTP-цепочка берёт черновик из протухшего `motok_[acc]`
(`k_draft0_b: bdr[tid] = motok[bacc[tid]]`). Это siblings-баг уже исправленного `argmax_final`
Примечание: в дереве на 01:2x вызов уже исправлен — flash.cu:9215: `k_argmax_conf_final<<<1, m > 32 ? 64 : 32, 0, st_>>>` ([w64] один поток на строку), так что пункт закрыт.
(`ops.cu:2492`: `<<<1, m > 32 ? 64 : 32>>>`). В армах лида он **не активен**: `conf_on_ = env_int("FLASH_MTP_CONF", 0)
&& !p_.pp()` (`flash.cu:3664-3666`), а под PP выключен всегда; плюс `conf_head_` ставится только в одиночной
цепочке. Патч — один символ: `k_argmax_conf_final<<<1, m > 32 ? 64 : 32, 0, st_>>>`.

### R5. План строк и черновики из разных шагов — это про приём, не про текст

`flash_pp.cpp:1011-1014`: `if (!(rows_live_run && b.live_seen && (b.inflight || !b.toks.empty() || !b.steps.empty())))
b.rows = std::max(0, r.rows);` — при дефолтном `FLASH_PP_ROWSLIVE=0` план (49) защёлкивается на `ahead` шагов, а
`k_lk_pick_b` пишет в `svt_` столько черновиков, сколько нашёл **этот** шаг. Мёртвые строки — всегда суффикс
`1+L .. rows-1`: при 33 это максимум 1 строка, при 49 — до 47.

Почему это НЕ портит текст (и почему на это не надо тратить раунд): `k_accept_b:331`
`while (a < kl && vtok[r0 + a + 1] == otok[r0 + a] && ...) a++;` — строка `a` принимается только если её *вход*
равен argmax предыдущей, а выдаётся всегда `otok` (`:337-338`). Значит любой принятый префикс самосогласован и
текст — жадное продолжение; мёртвые строки могут только укоротить приём. Косвенно это подтверждает замер:
49/63 теряют tok/s (491/716 против 1028), а не текст структурно.

Чинить всё равно стоит [вывод] §7 `docs/ROW32-DRAFT.md`: `lkb::seg_rows(std::min(b.rows, 1 + blk), b.rem, bk_, MAXP)`
в `flash_pp.cpp:1158` — план не может быть шире черновиков, которые pick только что положил.

### R6. Хвост GEMV-сплита: при 33 это 1 строка, при 49 — 17, при 63 — 31

`gemv.cu:1726-1729` (и `:2009-2013` для w16):

```c
if (m > 32 && !(s_on && pick_warps(w.n / 16, w.k / 128, true, true) == 1)) {  // two calls (rows independent)
    gemv_w8(w, x, ldx, y, ldy, 32, st);
    gemv_w8(w, x + (size_t)32 * ldx, ldx, y + (size_t)32 * ldy, ldy, m - 32, st);
    return;
}
```

Строки 0..31 при 33 и 49 идут **одним и тем же** вызовом с одними аргументами, поэтому 33 чист, а 49 — нет, только
если ломается **строка 32** (первая строка второго вызова). Второй вызов при 33 — это m = 1 (ветка `m <= 8`), при
49 — m = 17 (ветка 9..32: `xpack_kernel` + `gemv_w8s_kernel<3,8,1,3>` или `gemv_w8p_kernel`), при 63 — m = 31
(`<4>`). Отсюда проверка гипотезы — не код, а ручки: `QE_W8S=0` (уводит lm_head с `w8s` на `w8p`),
`QE_W8_HOIST=1`, `QE_W4HX_MODE`/`QE_W4HX_HALF=64` (для `gemv_w4hx`: mode 3 режет ровно по `hrows = 32`,
`gemv_x.cu:963-972`). Если текст чинится любой из них — место в хвостовых ядрах 9..32 строк; важно, что
33-строчный арм эту ветку **не проверяет вообще**.


## 3. Что проверить первым (после замера 01:20)

Порядок — от самого дешёвого и информативного; сборка нужна только в пункте 4.

1. Граница внутри 41..49, один прогон. FLASH_BLK_LMAX=44/46/47 (m = 45/47/48, NT = 6) против =48 (m = 49,
   NT = 7). Если 45..48 чисты, а 49 грязен — виноват инстанс NT=7 (R1b/R2), и версия про 48 строк
   окончательно снимается. Если 45..48 уже грязны — граница по m, а не по NT, и единственный кандидат
   такого вида — хвост GEMV-сплита m-32 (9 -> 13 строк, R3).
2. Один env, семейство за семейством, на m = 49: QE_W8S=0, затем QE_W8_HOIST=1, затем QE_W4HX_MODE=1,
   затем QE_W4HX_HALF=64, затем FLASH_ROWS_GEMV=9 FLASH_ROWS_GEMM=9. Паритет по тексту против d_w31.
   Первый чистый арм называет семейство (R1b).
3. HC одной правкой — m <= 40 / m > 40 в flash.cu:7029/:7041 (R2). Единственный способ проверить HC, не
   вводя новый макрос.
4. Телеметрия на 49 строках (2 строки печати, сборка): в Worker::batch_finish печатать rows/acc/em0, в
   hc_read — m и NT из NT_LAUNCH. По acc видно, обрывается ли приём на первой неправильной строке
   (ожидание: acc = 32..33 при m = 49 против acc = 40 при m = 41).
5. Если 1..3 не назвали семейство: FLASH_BDUMP=<prefix> при FLASH_GRAPH=0 (flash_batch.cuh:661-676) и
   сравнить R_ по слоям для одного и того же первого широкого шага при m = 41 и m = 49: строки 0..40
   обязаны совпасть побитно, и слой, где начнётся расхождение, назовёт виновника.


## 4. Точные ссылки

* `src/model.h` — 789-793 `dec_gemm_min/dec_gemm_rows`; 795-809 `mm4`; 823-831 `next_ll`, `rows_cap_`, `RowsCap`.
* `src/model.cpp` — 2063-2064, 2186, 2257-2269 (xh-ветки по `rows_cap_`); 2282, 2415, 2529 `RowsCap cap_guard(rows_cap_, kMaxBatchRows)`.
* `src/kernels/gemm.cu` — 4461-4493 `gemm_w4`: `cands[]`, `if (cd.tb < 128 && t > 4 * cd.tb) continue;`, `tune_map()`.
* `src/flash/flash.cu` — 402-418 `NT_LAUNCH`; 3517 `dn_fx_`; 8447 гейт `k_route_f`; 8455-8478 роутер; 8540 `NT_LAUNCH(m, k_moe_gu, ...)`; 8545-8550 фиксированная ветка `k_moe_dn`; 9214 `k_argmax_conf_final<<<1,32>>>`.
* `src/flash/flash_kernels.cuh` — 671-770 `k_hcd_x` (675 `xs[8*NT]`, 693 `XN/XIT/XC`, 759-769 epilogue); 958-1099 `k_hcu` (975-976 `hs/rinv[8*NT]`, 1010 `HIT`, 1093-1097 запись `x/xh`); 6543-6790 `k_moe_dn`/`_g`; 7191-7204 `k_argmax_conf_final`; 7378-7381 `k_vtok_lk`.
* `src/flash/flash_batch.cuh` — 20-30 `k_bmeta`; 325-345 `k_accept_b`; 391-392/420-421/459 `while (s < 64 ...)`; 448-472 `k_lk_pick_b`; 773 запуск `k_bmeta`; 790-800 приём/цепочка/`k_next_b`; 1182 `blk_got_`/`cnt`.
* `src/flash/flash_pp.cpp` — 1011-1014 защёлка плана; 1158-1159 `seg_rows`; 1201 `batch_launch(..., g.currows)`.
* `src/lk_budget.h` — 72-78 `cap`, 82-89 `draft_rows`, 214-222 `batch_seg_rows`, 236-242 `seg_rows`, 245-256 `bg_after_step`.
* `src/kernels/gemv.cu` — 1723-1790 `gemv_w8` (сплит + `gemv_w8s_kernel<5..8>`), 1904-1950 `gemv_w4h`, 2004-2030 `gemv_w16`.
* `src/kernels/gemv_x.cu` — 903-990 `gemv_w4hx` (режимы 0/2/3, `QE_W4HX_HALF = 32`).
* `bench/w64/results/f_w16|f_w31|f_w32|f_w48|f_w61.json` — те самые прогоны; в `f_w32` edit/edit2/repeat совпадают с `f_w31` байт в байт, в `f_w48` первое расхождение — символ 337 (`def step_1_1(rows, rows, ...)`), в `f_w61` — 401 (`keep input order`).
