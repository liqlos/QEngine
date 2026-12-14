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

### R1 (главный, проверяется без сборки). QE_DEC_GEMM = 33: при m >= 33 вся W4-математика уходит в prefill-GEMM

`src/model.h:789-808`:

```c
static int dec_gemm_min() {
    static const int v = env_int("QE_DEC_GEMM", 33);
    return v;
}
bool dec_gemm_rows(int m) const { return dec_gemm_min() > 0 && m >= dec_gemm_min() && rows_cap_ > kMaxGemvW4Tokens; }
...
void mm4(const W4& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, ...) {
    // QE_DEC_GEMM = R (default 33, 0: off): batched decode passes of >= R rows run the prefill GEMM (W4A8
    // when QE_PREFILL_INT8 covers the class) instead of the H16 GEMV
    if (dec_gemm_rows(m)) { gemm_w4(w, x, ldx, y, ldy, m, st); return; }
    if (h16_ && m <= rows_cap_) { ... gemv_w4h(w, xh, ldxh, y, ldy, m, st, yh, ldyh); } else { matmul(...); }
}
```

и подъём потолка на время batched-шага — `model.cpp:2282` / `:2415` / `:2529`:
`RowsCap cap_guard(rows_cap_, kMaxBatchRows);  // batched step: up to 64 rows on the decode kernels`
(`rows_cap_ = kMaxGemvW4Tokens = 32` по умолчанию, `model.h:826`).

Почему это лучший кандидат на "33 работает, 49/63 нет":
1. Это **единственное** переключение ровно на 33, которое видит весь слой, и оно *включается* уже на 33 — то есть
   33-строчный арм идёт по новому пути и он чист [замер: `f_w32` == `f_w31` байт в байт].
2. `gemm_w4` выбирает тайл по t **кост-моделью**: `cands[] = {{32,1,0.80},{64,1,0.93},{128,1,1.0},{128,2,0.96}}`
   (`gemm.cu:4486-4487`) и `if (cd.tb < 128 && t > 4 * cd.tb) continue;` (`:4493`). При t = 33..48 и t = 49..64
   выбранные `(tb, bks)` (и, на горячую, запись в `tune_map()`) могут различаться — то есть 49 строк впервые идут
   через prefill-тайл 64/128 со split-K, которого 33-строчный шаг не использует.
3. `gemm_w4` — **prefill**-код (в prefill t всегда кратно чанку, обычно >= 512); 49 — это первый в жизни этого ядра
   вызов с t между 33 и 64 для одного потока, в graph-capture, с `tl_prequant`/`tl_out16`-ветками
   (`gemm.cu:4461-4482`).

Механизм, который объясняет именно "одна строка, без каскада": при m = 49 неверными оказываются logits строки
0..32 первого широкого шага. Строка 0 коммитится всегда (`k_accept_b` выдаёт `e[1+0] = otok[r0]` независимо от
черновиков), поэтому один неверный argmax = ровно один лишний/заменённый токен в тексте, после чего приём
обрывается на первом несовпавшем черновике и генерация продолжается из нового состояния — что и видно в
`f_w48.json`: `def step_1_1(rows, rows, limit=None)` (лишний `rows`), и текст дальше совпадает с эталоном.

Проба (0 сборок, 2 ручки): `QE_DEC_GEMM=0` (или 65) на W48/W61. Если текст становится чистым — место в
`mm4`/GEMM-хендоффе, а не в лестницах строк. Если остаётся грязным — GEMM невиновен, идти в R2.

Патч-кандидат, если подтвердится: не гонять prefill-GEMM на малых t без проверки тайла, например
`if (dec_gemm_rows(m) && m >= 512) ...` (в decode такого t не бывает) или выставить `QE_DEC_GEMM=65` в армах до
разбора `gemm_w4` на t = 49..64.

### R2. Верхние ступени `NT_LAUNCH` (NT = 6..8) — новый, ни разу не проверенный код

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

### R4 (спящий дефект "поток на строку при 32 потоках"). `k_argmax_conf_final<<<1, 32>>>`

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

## 3. Что проверить первым (одна лестница, две ручки, ноль сборок)

Один прогон `bench/w64/row64.sh` с расширенной лестницей, паритет по тексту (не по tok/s), только c=1:

| арм | LMAX | m | NT | что отсекает |
|---|---|---|---|---|
| A | 31 | 32 | 4 | контроль (эталон) |
| B | 32 | 33 | 5 | контроль "фикс работает" |
| C | 40 | 41 | 6 | R2: NT >= 6 против "m >= 49" |
| D | 48 | 49 | 7 | баг лида |
| E | 56 | 57 | 8 | R2: NT = 8 (нечётные XC/HIT) |
| F | 48 | 49 | 7 | **`QE_DEC_GEMM=0`** — R1 |
| G | 48 | 49 | 7 | `QE_W8S=0` — R6 |

Порядок чтения результата:
1. **F чистый, D грязный -> R1** (prefill-GEMM на t = 49..64), править `mm4`/тайл `gemm_w4`.
2. F грязный, **C чистый -> R2 NT >= 7** (верхние ступени `k_hcd_x/k_hcu`), править ядра HC.
3. C грязный -> R2 NT >= 6, т.е. сама расширенная лестница, перепроверять по NT.
4. G чинится -> R6 (хвост 9..32 строк в `gemv_w8s/w8p/w4hx`).
5. Всё грязное, кроме A/B -> возвращаемся к R1 с `QE_DEC_GEMM` как единственным оставшимся переключением на 33.

Дополнительно, дешёвая телеметрия на этих же армах (2 строки печати, не меняют поведение): в `Worker::batch_launch`
после выбора `m` печатать `[wide] step rows=%d nseg=%d draftL(prev)=%d`, а в `Worker::batch_finish` —
`[wide] acc=%d em0=%d` по сегменту. По ним видно первый шаг, где `rows` прыгает 3 -> 49, и сколько строк реально
принято: при баге R1/R2 ожидается `acc = 32..33` (обрыв ровно на первой "неправильной" строке) вместо `acc >= 40`.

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
