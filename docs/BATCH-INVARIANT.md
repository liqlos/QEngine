# BATCH-INVARIANT: один переключатель, при котором логиты строки не зависят от m

Дата: 2026-12-14 ~02:50. Дерево `/data/qe-wt/mig230`, HEAD `6b4c232` (+ этот файл). Только чтение `src/`:
ничего не собрано и не запущено (docker/GPU запрещены). Метки: **[код]** — прочитано в коде, **[замер]** —
пересчитано из `bench/w64/results/*.json` (посимвольное сравнение, `parity.py`), **[вывод]** — следствие из
кода и замера, не прогон.

## 0. Abstract (EN)

One switch, `FLASH_BATCH_INVARIANT=1`, makes a decode row's logits independent of the step's row count m. It pins
every row-count-dependent choice of the decode path: exact fixed-point MoE down sums (`dn_fx_`, which also drops the
router's and DeltaNet's K slices, both gated on `!dn_fx_`), chunked key ranges for `k_qsa_dec` with the wave test
removed, one attention layout per decode launch (`kv1_dec`), the row-GEMV family off, and the HC family and the
row-count ceilings refused below `MAXM`. Eleven combinations that cannot be made invariant are refused by name.
Patch: 3 hunks, +55/-2 lines, one file (`src/flash/flash.cu`); the helper was compiled with `g++ -std=c++17 -Wall
-Wextra` and all eleven refusals were executed. Measured price of the covered part (FX + chunks): 993.8 -> 938.2
tok/s (-5.6 %) at c=1, 32 rows. Acceptance (§6): parity 4/4 at 49 and 63 rows against the 32-row arm **in the same
mode**. The recorded arms say that is not yet reached with today's knobs (2/4 at 49 rows), so the switch is
necessary but not proven sufficient: §5 explains why, §6.4 gives the one-run bisect that names what is left.

## 1. Что именно ломается

Строка decode-шага считает свои логиты через 48 слоёв, и почти каждое ядро решает, *как* разбить работу, по числу
строк шага. Два вида зависимости:

1. **порядок fp32-сумм** (класс A): одна и та же строка складывает свои вклады в другом порядке, когда m меняет
   длину job-листа или число слайсов K. Это не баг арифметики, а её свойство: результат верен до последних бит.
2. **выбор семейства ядер** по числу строк (класс B): за порогом строки считает другая реализация с другой
   арифметикой. Такой порог не чинится настройкой внутри семейства — его можно только *запинить* на одну сторону.

Эти два бита и есть весь «потолок 32 строк». Наблюдаемая картина «41 строка чиста, 47 половина, 48-49 грязно» —
не порог, а вероятность: чем шире шаг, тем больше пар (строка, шаг), где логиты уходят на последние биты и
near-tie токен переворачивается. Перевёрнутый токен рвёт цепочку приёма, поэтому падает и tok/s (в грязных армах
это accept, а не время ядер).

### 1.1 Замер: что уже проверено (фикстура n_/x_, PP 23/17, c=1, --mtp-k 2, edit+repeat x 2, 300 токенов, T=0)

| арма | строк m | env сверх базы | паритет с 32-строчным `n_w31` | первый разрыв | средний tok/s |
|---|---|---|---|---|---|
| `n_w31` | 32 | — (эталон) | 4/4 | — | 993.8 |
| `n_w31_fx` | 32 | `FLASH_ATTN_CHUNK=1` | 4/4 | — | 936.2 |
| `x_w31_both` | 32 | `CHUNK=1 MOE_DN_FX=1` | 4/4 | — | 938.2 |
| `n_w48` | 49 | — | 0/4 | edit 337, repeat 335 | 683.4 |
| `n_w48_fx` | 49 | `FLASH_ATTN_CHUNK=1` | 2/4 (edit чист) | repeat 335 | 820.1 |
| `n_w48_moefx` | 49 | `FLASH_MOE_DN_FX=1` | 2/4 (edit чист) | repeat 675 | 962.4 |
| `x_w48_both` | 49 | `CHUNK=1 MOE_DN_FX=1` | 2/4 (edit чист) | repeat 335 | 823.2 |
| `x_w61_both` | 64 | `CHUNK=1 MOE_DN_FX=1` | 0/4 | edit 322, repeat 685 | 767.6 |
| `h_w48_pfhc` | 49 | `HC_DEC_MAX=40` | 2/4 (repeat чист) | edit 331 | 752-1124 |
| `d_w40`/`e_w44` | 41/45 | — | 4/4 | — | 673-1038 |

Что из этого следует [замер]:

* Три 32-строчные армы взаимно 4/4 — на 32 строках ни один из режимов не трогает текст, поэтому эталон можно
  брать в любом из них.
* `FLASH_MOE_DN_FX=1` чинит **edit** (0/4 -> 2/4): это класс A1, порядок сумм down-проекции MoE.
* `FLASH_ATTN_CHUNK=1` содержит `MOE_DN_FX` (по умолчанию `dn_fx_ = FLASH_MOE_DN_FX ?: FLASH_ATTN_CHUNK`) и
  добавляет chunked-attention; паритет тот же 2/4, но **первый разрыв стоит в другой позиции** (335 против 675).
  Значит chunked-attention меняет числа, но не переворачивает тот near-tie, который решает паритет.
* Отсюда: подтверждён **один** m-зависимый порядок (A1), а не два; оставшийся флип сидит либо в классе B, либо в
  месте, которое код не называет (§5).
* `HC_DEC_MAX=40` чинит repeat и ломает edit — ручка переключает семейство HC, поэтому она физически не может дать
  4/4 (§2.2, B1). Это же объясняет, почему «потолок 32» искали в HC и не нашли.

## 2. Инвентарь m-зависимых мест decode-пути

«Нейтрализуется» — тем, что уже есть в дереве. **A** — порядок сумм, **B** — выбор семейства по числу строк,
**C** — проверено и чисто (чтобы не искать снова).

### 2.1 Класс A — порядок fp32-сумм зависит от m

| # | место | почему порядок зависит от m | чем нейтрализуется |
|---|---|---|---|
| A1 | `k_moe_dn_g` / `k_moe_dn`, разделение job-листа по 8 варпам: `flash_kernels.cuh:6982-6983` (и `:6551-6552`), эпилог `:7072-7076` (и `:6771`) | `nj = *njobs` — это объединение экспертов **всех** строк шага; `jb0/jb1 = warp*nj/8` сдвигаются с m, значит каждая строка складывает вклады разных экспертов в разных группах и в разном порядке | `FLASH_MOE_DN_FX=1` (`dn_fx_`: точные fixed-point суммы `xh_flush_fx`, `flash_kernels.cuh:6533-6554`) или `FLASH_MOE_DN_1W=1` (варп 0 идёт по списку в порядке — отладочный) |
| A2 | роутер: K по `FLASH_ROUTER_KS` блокам на тайл, `flash.cu:8454-8465`; `k_topk_rows` суммирует слайсы `flash_kernels.cuh:5834-5846`; сам сплит — `gemv_w8_ks` (`gemv.cu:1663-1689`) | сплит включён только на `m = 17..32` (`FLASH_KS_MIN_ROWS`) и `bnseg_ >= 2`; при `m >= 33` роутер идёт одним `gemv_w8`. Сумма логитов строки = `x0+x1` против одного прохода — другой порядок, а top-10 по near-tie даёт **другого эксперта** | гейт `!dn_fx_` в том же `if` (`flash.cu:8461`), т.е. его снимает A1; отдельно — `FLASH_ROUTER_KS=1` |
| A3 | DeltaNet a/b GEMV: `abn` в `flash_batch.cuh:545-551`, слайсы суммирует `k_dn_qk` (`flash_kernels.cuh:1354-1361`) | `abn = 4` при `m = 17..MAXM` и `bnseg_ >= 2`, иначе 1: две строки одной длины шага получают разное число слайсов K | гейт `!dn_fx_` там же; отдельно — `FLASH_DNAB_KS=1` |
| A4 | форма ключевого сплита decode-attention: `qd_mint` (`flash.cu:439-448`) + `k_qsa_dec` (`flash_kernels.cuh:4312-4334`) | `NKV*rows*splits > 2*nsm` — тест **на число строк**: при m <= 16 `mint = 0` (все 8 сплитов), при m >= 17 `mint = +16` (Se = clamp(ntile/16)). Разные границы ключей = разный порядок | `FLASH_ATTN_CHUNK=1` (mint < 0, chunk c = сплит c из S0) — но тест волны остаётся, поэтому в переключателе он снят совсем |
| A5 | k_moe_dn_g: порядок вкладов *одной* строки внутри job-а | не зависит: тайлы идут по `t0 += 8`, каждый ряд попадает ровно в один тайл, аккумулятор — на (варп, строка) | — (только A1) |

### 2.2 Класс B — семейство ядер выбирается числом строк

| # | место | порог | что меняется | статус в `FLASH_BATCH_INVARIANT=1` |
|---|---|---|---|---|
| B1 | HC: `hc_read` (`flash.cu:7029-7030`) | `m <= FLASH_HC_DEC_MAX` (по умолчанию `MAXM`) | decode `k_hcd_x`/`k_hc_mid_dec`/`k_hcu` против prefill `hcd_pf2`/`k_hc_mid_pf`/`k_hcu_pf3` — **другая арифметика** (`flash.cu:6937-6941`: 2 K-сплита против 4 с fixed-point) | **CHECK**: `HC_DEC_MAX >= MAXM`; иначе отказ по имени |
| B2 | раскладка KV1: `kv1_dec(rows)` (`flash.cu:435-438`) | `rows > 16` | `k_qsa_dec<true>` (2 блока на SM, 100 KB carveout) против `k_qsa_dec<false>`; дерево называет их бит-идентичными («same tiles, same sums», `flash.cu:421-423`) | **пин** `kv1_dec() = true` — цена +0.5 % на 16 строках |
| B3 | row-GEMV: `g_rows_min` (`flash.cu:450-451`) | `m >= FLASH_ROWS_GEMV` (по умолчанию 65 = выкл) | `k_rows_gemm`/`k_rows_gemv` вместо `gemv_w16_rows` | **пин** `g_rows_min = MAXM+1`; `FLASH_ROWS_GEMV in 1..MAXM` — отказ |
| B4 | негруппированный MoE: `grouped` (`flash.cu:8444-8445`), `NT_LAUNCH` (`flash.cu:402-418`) | `m >= 9`, иначе `FLASH_MOE_G=0`/`FLASH_ROUTE=2` | 8-строчные тайлы, не более 4 (32 строки): на m > 32 строки выше 32-й не считаются (`CHECK(nt <= 4)` в `flash.cu:8510`) | **CHECK**: `FLASH_MOE_G>0` и `FLASH_ROUTE != 2` |
| B5 | W4 GEMV: `gemv_w4h` (`gemv.cu:1913`) -> `gemv_w4hx` (`gemv_x.cu:903`), правило `mode` (`gemv_x.cu:918-922`) | `m > kMaxGemvW4Tokens = 32` | 33..64 строк идут `gemv_w4hx` (mode 2 — `gemv_w4hz` для tiles <= 320, mode 0 — staged с кросс-блочной редукцией), а 25..32 — `gemv_w4hp` (mode 3); комментарии называют это «same numerics», но это ровно **граница эталона** 32 -> 33 | не пинится (обе стороны легальны); вынесен в §5 как главный подозреваемый, проверяется `QE_W4HX_MODE` |
| B6 | lm_head: `gemv_w8` -> `gemv_w8s_kernel<NT,WB,1,S>` (`gemv.cu:1766-1776`) | `ntiles = ceil(m/8)` | инстансы NT 2..8; S (стадии) = 3 при NT <= 5 и 2 при NT 6..8. Сумма по K — одним варпом в порядке `gi`, S только стадия smem, поэтому «bit-identical» (`gemv.cu:1217`) [код] | не требуется (см. §5.2) |
| B7 | `idx_local_threads(rows)` (`flash.cu:7449`) | `rows > MAXM` | только prefill; на 1..64 константа | — |
| B8 | пути только для `m <= 8`: ELC (`flash.cu:7074`), fused all-reduce (`fz_take`), fp16-обмен q (`dec_inv`) | `m <= 8` | другой код на 8 и 9 строках | ELC и FZAR по умолчанию 0 -> **CHECK**; `FLASH_DEC_INV` по умолчанию 1 -> **CHECK** |

### 2.3 Класс C — проверено, m-зависимости нет

* `k_moe_gu_g` (`flash_kernels.cuh:6364-6500`): деление по 4 варпам идёт по `groups = H>>7` (**K**, не строки),
  `red[4][NT][32][4]` складывается `w2 = 1..3` в фиксированном порядке. Число строк в job-е (`cnt`) на порядок не
  влияет: активация пишется по (job, номер строки шага). [код]
* `k_moe_dn_g`: аккумулятор `sacc_a[warp][row][16]`, финальная сумма по варпам — фиксированный цикл; единственная
  m-зависимость — *какому* варпу достался job (A1). [код]
* `head()` (`flash.cu:9175-9210`): h4r (INT4-скрин + точный rescore top-R) и обычный `gemv_w8`; оба при
  `m <= kH4MaxRows = 64`. `argmax_local<<<m,1024>>>` — блок на строку, `argmax_final<<<1, m>32?64:32>>>` —
  **поток на строку** (`ops.cu:2485-2493`): порядок внутри строки не зависит от размера блока. [код]
* `k_bmeta`, `k_accept_b`, `k_jobs`/`k_jobs_p`, `k_topk_rows<<<m,NE>>>`: целочисленные, по строке/сегменту.
* Сплит `gemv_w8`/`gemv_w16`/`gemv_w4` при `m > 32` на два вызова (32 + m-32): строки 0..31 считаются теми же
  аргументами (`gemv.cu:1726-1729`, `:2005-2012`, `:1967-1971`). [код]
* `k_attn_merge<<<dim3(NQ,m),HD>>>` (`flash_batch.cuh:643`): сумма по z = 0..dec_split_-1 в фиксированном порядке.
* `k_ple_*`, `k_dn_conv_b`, `k_dn_rec_b` (рекуррентность по строкам внутри сегмента), `k_qsa_prep`, `k_qsa_rowt`:
  по строке. `k_hcu<NT>`/`k_hcd_x<NT>`: NT входит в размеры staging и границы `j < NT`, но не в порядок сумм по K.

## 3. Переключатель `FLASH_BATCH_INVARIANT=1`

Один env, bool. Читается **один раз** в `batch_invariant()` (`src/flash/flash.cu`, function-local `static`), оттуда —
в четыре точки чтения и в отказы. Значение не зависит от m, поэтому захваченный CUDA-граф и eager-шаг дают одно
и то же (mint перестаёт зависеть от `rows`, `kv1_dec` становится константой).

| что пинится | где читается | значение при `BINV=1` | было (по умолчанию) |
|---|---|---|---|
| точные суммы MoE-down | `dn_fx_`, `Worker::alloc_full` | 1 | `FLASH_MOE_DN_FX`, иначе `FLASH_ATTN_CHUNK`, иначе 0 |
| роутер / DeltaNet a-b: без K-слайсов | `moe()` (`flash.cu:8461`), `gdn_b` (`flash_batch.cuh:550`) | `rks = 1`, `abn = 1` (через `!dn_fx_`) | 2 и 4 на 17..32 строках, `bnseg_ >= 2` |
| форма ключевого сплита | `qd_mint` | `mint = -DMIN` **всегда** (тест волны снят) | 0 при `m <= 16`, `+DMIN` при `m >= 17` |
| раскладка attention | `kv1_dec` | всегда `true` | `rows > 16` |
| row-GEMV-семейство | `gemv_w16_rows` | `g_rows_min = MAXM+1` (выкл) | `FLASH_ROWS_GEMV` (65) |
| семейство HC | `hc_read` | **CHECK** `FLASH_HC_DEC_MAX >= MAXM` | `MAXM` |
| decode-attention ядро | `batch_invariant()` | **CHECK** `FLASH_ATTN_DEC = 1` | 1 |

Отказы (11) — печатают `check failed` с именем виновника и завершают процесс, а не деградируют молча. Семь из них —
прямое противоречие режиму; четыре — порог/семейство, которое переключает арифметику по строкам:

| отказ | почему нельзя «поправить на лету» |
|---|---|
| `FLASH_ATTN_DEC=0` | chunked-сплиты ключей живут только в дефолтном decode-ядре |
| `FLASH_ATTN_DMIN<=0` | `mint = 0` не имеет chunk-формы, ключевой сплит снова следует за размером запуска |
| `FLASH_ATTN_CHUNK=0` (задан явно) | противоречие: режим включает chunked-сплиты |
| `FLASH_MOE_DN_FX=0` (задан явно) | противоречие: режим включает точные суммы |
| `FLASH_MOE_G=0` или `FLASH_ROUTE=2` | негруппированный MoE тайлит строки по 8 и не умеет > 32 (`CHECK(nt <= 4)`, `flash.cu:8510`) |
| `FLASH_ROWS_GEMV in 1..MAXM` | row-GEMV-семейство забирает строки с этого порога: другая арифметика |
| `FLASH_DEC_INV=0` | тип обмена q у decode-attention выбирается по числу строк |
| `FLASH_HC_DEC_MAX < MAXM` | выше потолка строка уходит в prefill-HC: другая арифметика (B1) |
| `FLASH_ELC=1` | цепочка decode-HC только для `m <= 8` |
| `FLASH_FZAR=1` | fused all-reduce только для `m <= 8` |

Что **не** трогается и почему: `FLASH_ATTN_SPLIT`/`FLASH_ATTN_DSPLIT` (константы запуска, от m не зависят);
`FLASH_MOE_GY`/`FLASH_JOBS_NB` (какой блок считает job — на строку не влияет, каждый job считается одним блоком);
`FLASH_MOE_DN_1W` (при FX избыточен и не вреден); `FLASH_QD_KV1` (не про число строк); `FLASH_DETERMINISTIC`
(это prefill-ось, отдельный режим).

Границы обещания: **decode-путь, m in [1, MAXM]**; для 9..MAXM m-зависимых путей не остаётся, переход 8 <-> 9 —
отдельный тест (§7). Prefill — отдельная ось (слот-окна `k_moe_sum_w`, `detpart_`);
кросс-сборка/кросс-карта не обещаются, кроме FX-сумм: масштаб `kDnFx = 2^-30` — константа, поэтому они одинаковы
в любой сборке.

## 4. Патч

Один файл, три хунка, +55/-2 строки. `patch -p1` из корня дерева (или `git apply`).

```diff
--- a/src/flash/flash.cu
+++ b/src/flash/flash.cu
@@ -432,7 +432,58 @@
     }();
     return v;
 }
+// [binv] FLASH_BATCH_INVARIANT=1: a row's logits must not depend on the step's row count m (review M1, [qfn-boot-det]).
+// One switch for every row-count-dependent choice of the decode path; the combinations that cannot be made invariant are
+// refused by name instead of degrading silently. What it pins:
+//   dn_fx_ = 1               (Worker::alloc_full)  exact fixed-point MoE down sums (k_moe_dn / k_moe_dn_g). The job list
+//                            is the union of every row's experts, so its length nj moves with m and the 8-warp split over
+//                            it is a per-row sum order; the integer sums are exact, so the split stops mattering. The
+//                            router's K slices (FLASH_ROUTER_KS, moe()) and the DeltaNet a/b slices (FLASH_DNAB_KS,
+//                            flash_batch.cuh) are gated on !dn_fx_ and fall away with it.
+//   qd_mint = -DMIN          (qd_mint)             chunked key ranges of k_qsa_dec. The wave test that picks between
+//                            mint = 0 and mint = +DMIN depends on rows, so m = 1 and m = 64 took different key splits.
+//   kv1_dec() = true         (kv1_dec)             one attention layout for every decode row count (the tree calls the
+//                            two layouts bit-identical; pinning costs the 16-row case +0.5 %).
+//   g_rows_min = MAXM + 1    (gemv_w16_rows)       the row-GEMV family (k_rows_gemm / k_rows_gemv) never takes over.
+//   FLASH_HC_DEC_MAX >= MAXM (hc_read)             the HC family (k_hcd_x / k_hc_mid_dec / k_hcu vs hcd_pf2 /
+//                            k_hc_mid_pf / k_hcu_pf3) is a row-count switch with a different arithmetic on each side.
+// Refused, each of these makes a row's numbers follow m in a way no other setting repairs: FLASH_ATTN_DEC=0,
+// FLASH_ATTN_DMIN<=0, FLASH_ATTN_CHUNK=0, FLASH_MOE_DN_FX=0, FLASH_MOE_G=0, FLASH_ROUTE=2, FLASH_DEC_INV=0,
+// FLASH_HC_DEC_MAX < MAXM, FLASH_ROWS_GEMV in 1..MAXM, FLASH_ELC=1, FLASH_FZAR=1.
+static bool batch_invariant() {
+    static const bool on = [] {
+        if (!env_int("FLASH_BATCH_INVARIANT", 0)) return false;
+        const long long dmin = env_int("FLASH_ATTN_DMIN", 16);
+        const int gmin = env_int("FLASH_MOE_G", 9), rtm = env_int("FLASH_ROUTE", 0);
+        const int rgm = env_int("FLASH_ROWS_GEMV", MAXM + 1), hcm = env_int("FLASH_HC_DEC_MAX", MAXM);
+        if (!env_int("FLASH_ATTN_DEC", 1))
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_ATTN_DEC=0: the chunked key splits live in the default decode kernel");
+        if (dmin <= 0)
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_ATTN_DMIN=%lld: mint = 0 has no chunk form, the key split then follows the launch size", dmin);
+        if (env_set("FLASH_ATTN_CHUNK") && !env_int("FLASH_ATTN_CHUNK", 1))
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_ATTN_CHUNK=0: unset it, the switch turns the chunked key splits on");
+        if (env_set("FLASH_MOE_DN_FX") && !env_int("FLASH_MOE_DN_FX", 1))
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_MOE_DN_FX=0: unset it, the switch turns the exact down sums on");
+        if (gmin <= 0 || rtm == 2)
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 needs grouped routing (FLASH_MOE_G=%d, FLASH_ROUTE=%d): the non-grouped MoE tiles the rows in 8-row groups", gmin, rtm);
+        if (rgm > 0 && rgm <= MAXM)
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_ROWS_GEMV=%d (1..%d): the row-GEMV family would take over at that row count", rgm, MAXM);
+        if (!env_int("FLASH_DEC_INV", 1))
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_DEC_INV=0: the decode attention exchange follows the row count");
+        if (hcm < MAXM)
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_HC_DEC_MAX=%d (< %d): rows above the ceiling take the prefill HC kernels, another arithmetic", hcm, MAXM);
+        if (env_int("FLASH_ELC", 0))
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_ELC=1: the decode HC chain is an m <= 8 path");
+        if (env_int("FLASH_FZAR", 0))
+            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_FZAR=%d: the fused all-reduce is an m <= 8 path", env_int("FLASH_FZAR", 0));
+        fprintf(stderr, "[flash] batch invariant mode: exact fixed-point MoE down sums, chunked decode key splits, one kernel family per row count "
+                        "(measured cost -5.6 %% tok/s at c=1, 32 rows: 993.8 -> 938.2)\n");
+        return true;
+    }();
+    return on;
+}
 static bool kv1_dec(int rows) {
+    if (batch_invariant()) return true;  // [binv] one attention layout for every decode row count
     const int kv1d = kv1_dec_mode();
     return kv1d == 2 || (kv1d == 1 && rows > 16);  // 16 rows (c=4 MTP): KV1 +0.5 %, 32 rows at 16K: -1.6 %
 }
@@ -444,11 +495,13 @@
     // a one-wave launch (negative mint: k_qsa_dec chunks), so a row's attention does not depend on the launch size
     // (full batch invariance; n=8 +2.6 % ms/step, server agent c=8 -8.6 % tok/s, user decision 2026-11-06: off by default, on in the md5 gates)
     static const bool chunk = env_int("FLASH_ATTN_CHUNK", 0);
+    if (batch_invariant()) return -v;  // [binv] one form for every launch size: m = 1 and m = 64 take the same key split
     return NKV * rows * splits > 2 * nsm ? (chunk ? -v : v) : 0;
 }
 // W16 GEMV over any row count (<= 64 rows per call; ksplit: partial slices at y + s * ystride)
 static const bool g_rows_gemm = env_int("FLASH_ROWS_GEMM", 1);  // smem-staged GEMM (N % 64 == 0)
-static const int g_rows_min = env_int("FLASH_ROWS_GEMV", MAXM + 1);  // 0: off
+// [binv] the row-GEMV family is another arithmetic: with the invariant switch the row count can never pick it
+static const int g_rows_min = batch_invariant() ? MAXM + 1 : env_int("FLASH_ROWS_GEMV", MAXM + 1);  // 0: off
 static void gemv_w16_rows(const W16& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, int ksplit = 1,
                           size_t ystride = 0) {
     if (g_rows_min > 0 && m >= g_rows_min && ksplit == 1) {
@@ -3514,7 +3567,7 @@
     njobs_ = (int*)dalloc(4);
     // decode MoE down sums: exact fixed point with full batch invariance (FLASH_ATTN_CHUNK=1, or FLASH_MOE_DN_FX=1 alone;
     // c=8 k_moe_dn_g +4.5 % per launch, [qfn-boot-det]), else float (default)
-    dn_fx_ = env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0));
+    dn_fx_ = batch_invariant() ? 1 : env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0));  // [binv]
     // job lists: a job is one local group of a routed expert (+ the shared expert's), at most the card's local groups
     // (3 cards: 896, 2 cards: ~1283 -> 1312); prefill jobs add the 64-row chunks of the batch's experts
     maxjob_ = std::max(MAXJOB, (plan_groups(p_) + 8 + 31) / 32 * 32);
```

Что проверено на этом патче (без GPU):

* `patch -p1 --dry-run` на копии дерева — применяется чисто, 3 хунка, без fuzz.
* helper `batch_invariant()` собран отдельным TU: `g++ -std=c++17 -Wall -Wextra -O1` — без предупреждений;
  все 11 отказов прогнаны через `env`, каждый печатает своё сообщение; `BINV=1` без конфликтов печатает banner и
  возвращает 1; без переменной — 0 (поведение не меняется).
* Предусловие режима: per-device латч `dn_g_attrs(dev_)` (`flash.cu:2661-2678`, коммит `3b6a878`) — уже в дереве;
  без него FX молча падал бы на картах 1..N (находка #2 из `REVIEW-W64.md`). Сейчас attr ставится на каждую карту,
  но 64 KiB smem нужны только FX-пути — то есть `FLASH_BATCH_INVARIANT=1` опирается на этот фикс.

## 5. Цена и чего переключатель не обещает

### 5.1 Что дороже

| место | что именно дороже | число |
|---|---|---|
| FX MoE-down | smem аккумуляторов 32 -> 64 KiB на блок (`dn_g_smem`, `flash_kernels.cuh:6963`): 3 -> 1 резидентный блок на SM. Сетка 160 блоков (`H/16 = 2560/16`) на 82 SM — две волны в обоих случаях, теряется перекрытие внутри волны; на каждый выход +1 `__ll2float_rn`, на каждый терм — перевод в целое | **+4.5 %/запуск** при c=8 (`flash.cu:3515-3516`) |
| chunked attention | сетка та же `(NKV, m, dec_split_)`, но блок `z >= S` выходит сразу; при ключах < ~1.8k токенов `S = min(8, ntile/16) < 8`, т.е. меньше полезных блоков (короткий контекст c=1) | **+2.6 % мс/шаг** при n=8, **-8.6 % tok/s** при c=8 (комментарий `flash.cu:443-445`) |
| роутер без K-сплита | 33 блока вместо 66 на 33 тайла, только на 17..32 строках; весь роутерный узел при m=4 — 8.0 + 5.5 + 4.8 us/слой (`flash_kernels.cuh:6110`) | < 1 % шага |
| DeltaNet a/b без слайсов | 2 блока вместо 8 (2 тайла x 4 слайса) + `k_dn_qk` читает один слайс | < 0.5 % шага |
| KV1 всегда | KV1 и на 9..16 строках | **+0.5 %** (16 строк), -1.6 % (32 строки, 16K) — `flash.cu:437` |
| row-GEMV выкл, HC-потолок | как было по умолчанию | 0 |

Почему FX, а не `nwj = 1` (это была первая идея в `HC-EPILOGUE.md` §5, P2): `k_moe_dn_g` идёт сеткой 160 блоков по 8 варпов (256 потоков), и при `nwj = 8` job-лист делят все 8 варпов — 1280 работающих варпов. При `nwj = 1` (`FLASH_MOE_DN_1W=1`) список последовательно проходит только варп 0 каждого блока: 160 варпов вместо 1280, в 8 раз меньше параллелизма по памяти на ядре, которое читает веса экспертов (по 32 KiB на job). FX оставляет все 8 варпов и добавляет только целочисленную арифметику — поэтому из двух вариантов выбран FX; дерево оценивало цену обоих одинаково («price as FX: +4.5 %/launch at c=8»), но у `nwj = 1` эта оценка — нижняя граница, а не замер.

Итог по замеру (32 строки, c=1, PP 23/17, тот же текст 4/4):

* `n_w31` 993.8 -> `n_w31_fx` 936.2 = **-5.80 %** (FX + chunked attention, т.е. 4 из 6 сайтов);
* `n_w31` 993.8 -> `x_w31_both` 938.2 = **-5.59 %** (+ `MOE_DN_FX` явно).

Это чистое время ядер: у всех трёх арм текст побитово одинаков, значит accept и число шагов те же. На 49 строках
честного числа нет: в грязных армах tok/s едет за accept (683 у `n_w48` против 823 у `x_w48_both` — это не цена
режима, а то, что один перевёрнутый токен рвёт цепочку черновиков), поэтому цену режима надо мерить на 32 строках
и переносить отношением: те же ядра, их доля в шаге с m не растёт.

### 5.2 Почему 4/4 может не получиться с одного переключателя

В диапазоне 33..64 у строк 0..31 меняются только: длина job-листа (A1, закрыт), инстансы по `ntiles` (B5, B6) и
кросс-блочная редукция W4 (B5). Всё остальное — кандидаты на «бит-идентично»: `k_qsa_dec<true>` против `<false>`
(B2, но обе стороны > 16 строк, значит не наш случай), HC-decode против prefill (B1, но при `HC_DEC_MAX = MAXM`
обе армы на одной стороне), `gemv_w4hx` mode 2/0 против `gemv_w4hp`/`gemv_w4hw4` (B5 — **граница ровно 32 -> 33**, т.е.
эталон и широкий шаг всегда на разных сторонах), `gemv_w8s_kernel<NT>` (B6, NT 4 у эталона против 7-8 у 49-64 строк).

Замер `x_w48_both` = 2/4 при уже включённых A1 и A4 означает: либо одно из утверждений «bit-identical» ложно, либо
осталось место, которого код не называет. [вывод]

Градация «41 и 45 чисты, 47 половина, 48-49 грязно» при **одних и тех же** инстансах (NT = 6 у всех 41..48) — это
вероятность, а не порог: разница есть уже на 33 строках, но переворачивает токен редко, а чем шире шаг, тем больше
пар (строка, шаг). Такой профиль указывает на **B5**, а не на HC: HC-версия была отвергнута именно этим доводом
(`docs/HC-EPILOGUE.md` §1, §4), и она же объясняет, почему `HC_DEC_MAX=40` «чинит repeat и ломает edit» — он не
чинит, а меняет арифметику.

Поэтому переключатель — необходимое, но не доказанно достаточное условие. Достаточность доказывает приёмка (§6.3),
а местоположение остатка — §6.4.

## 6. Приёмка

### 6.1 Армы (скрипт ниже — как `bench/w64/binv.sh`; база и фикстуры как в `fxboth.sh`)

Одна сборка, по одному контейнеру, `--keep`, `[lkstats]` забирать из `docker logs` **до** `docker rm`.

```sh
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 \
   --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 \
   --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt \
   --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
ARGS='--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0'
# ab.py: --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 300 --temperature 0 --keep
run b_ref    --env FLASH_BLK_LMAX=31 --env FLASH_BATCH_INVARIANT=1   # эталон: 32 строки, ТОТ ЖЕ режим
run b_w48    --env FLASH_BLK_LMAX=48 --env FLASH_BATCH_INVARIANT=1   # 49 строк
run b_w62    --env FLASH_BLK_LMAX=62 --env FLASH_BATCH_INVARIANT=1   # 63 строки
run b_w63    --env FLASH_BLK_LMAX=63 --env FLASH_BATCH_INVARIANT=1   # 64 строки (потолок MAXM), опционально
run c_ref    --env FLASH_BLK_LMAX=31                                 # режим-выкл: контроль цены
```

### 6.2 Сравнение

```sh
python3 bench/w64/parity.py bench/w64/results/b_ref.json bench/w64/results/b_w48.json
python3 bench/w64/parity.py bench/w64/results/b_ref.json bench/w64/results/b_w62.json
```

Эталон — 32-строчная арма **в том же режиме** (`b_ref`), а не `n_w31`: в invariant-режиме другой порядок сумм, и
сравнивать его с дефолтным эталоном значит сравнивать две арифметики (этот урок уже записан в `HC-EPILOGUE.md` §6.4).
Паритет = посимвольное равенство текста по каждому (сценарий, concurrency, номер запроса), как в `parity.py`.

### 6.3 Число, которое решает

* **4/4 на 49 строках И 4/4 на 63 строках** (итого 8/8) против `b_ref`. Это и есть «логиты строки не зависят от m»;
  всё, что меньше, — не приёмка, а диагноз.
* Цена: `b_ref` >= **0.93 x** `c_ref` tok/s (сегодня 938.2 / 993.8 = 0.944).
* Диагноз (не гейт): `offered`/`accepted`/`accept_rate` из `[lkstats]` должны совпасть с `b_ref`; в логах обоих
  рангов — строка `[flash] batch invariant mode:`.

Промежуточные исходы читаются так:

| исход | что значит |
|---|---|
| 8/8 | режим достаточен; осталось записать цену и включить его воротами |
| 4/4 на 49, 2/4 на 63 | остаток сидит в инстансах NT 7..8 (B5/B6) — узкий диапазон, §6.4 шаг 2 |
| 2/4 на 49 (как сегодня) | остаток не в A1/A4; §6.4, первый слой, где расходится остаток строки 0 |
| 0/4 на 49, 4/4 на 63 | подозрение на переполнение/порчу в 49-строчном шаге (не численность), смотреть «[w64]»-буферы |

### 6.4 Если 8/8 нет: локализация за один прогон

1. `FLASH_BDUMP=/tmp/bd FLASH_GRAPH=0` (`flash_batch.cuh:669`) — по-слойный дамп остатка строк сегмента 0. Два
   прогона в режиме `BINV=1`: m = 32 и m = 49. Сравнить по слоям остаток строки 0 (первые `RW` float-ов, `p_.rank == 0`).
   Первый слой, где побитово разошлось, и есть узел: mixer (HC / attention) или MoE.
2. По узлу — env-пробы без сборки: `QE_W4HX_MODE=2|3|0` (W4-семейство, B5), `QE_W8S_WB=4` (head, B6),
   `FLASH_HCS=0` (HC-семейство). Если текст на 49 строках едет от `QE_W4HX_MODE`, то у B5 нет канонической
   арифметики и правка должна дать `gemv_w4hx` один и тот же порядок для всех mode (или пин на один mode, который
   обязан совпасть с 32-строчным путём).
3. Правка ядра — уже вне этого патча; в этом файле её нет намеренно (без GPU её нельзя проверить).

## 7. Границы

* **Prefill** не покрыт: там своя ось (слот-окна `k_moe_sum_w`, `detpart_`, `FLASH_DETERMINISTIC`) — строка промпта
  и так не зависит от размера промпта, но это другой механизм и другой тест.
* **m <= 8**: пути `ELC`/`FZAR` в режиме запрещены, `FLASH_DEC_INV`/`FLASH_QX16_DEC` остаются по умолчанию;
  гарантия заявлена для `m in [9, MAXM]`, переход 8 <-> 9 — отдельный тест.
* **Повторяемость во времени** (две одинаковые армы) в этом файле не измерялась.
* **Цена** измерена на 32 строках и перенесена отношением; прямой замер на 49/63 строках требует чистых арм
  (то есть 8/8), иначе tok/s мерит accept, а не ядра.

## 8. Точные ссылки

* `src/flash/flash.cu` — 402-418 `NT_LAUNCH`; 421-423 «KV1 bit-identical»; 435-438 `kv1_dec`; 439-448 `qd_mint`;
  450-451 `g_rows_gemm`/`g_rows_min`; 2661-2678 `dn_g_attrs`; 3515-3517 `dn_fx_`; 3596-3603 `attn_split_`/`dec_k_`;
  3749-3751 `lk_lmax_`; 6937-6941 `hcd_pf2` (2 vs 4 K-сплита); 7029-7030 `hc_dec_max`/`hcs`; 7449 `idx_local_threads`;
  7605-7606 `FLASH_DEC_INV`; 8444-8445 `grouped`; 8454-8465 `rks`; 8489 `maxj`; 8499/8536 `FLASH_MOE_GY`; 8510
  `CHECK(nt <= 4)`; 8539-8541 `k_moe_dn_g`; 9175-9210 `head()` (h4r и обычный).
* `src/flash/flash_kernels.cuh` — 672-720 `k_hcd_x`; 975-1097 `k_hcu`; 1354-1361 `k_dn_qk` (слайсы a/b);
  4312-4334 `k_qsa_dec` (mint/chunk); 5834-5846 `k_topk_rows` (nsplit); 6110 роутерный узел (8.0+5.5+4.8 us);
  6364-6500 `k_moe_gu_g`; 6533-6554 FX (`kDnFx`, `xh_flush_fx`); 6551-6552 и 6982-6983 `nwj`; 6963 `dn_g_smem`;
  7072-7076 эпилог `k_moe_dn_g`.
* `src/flash/flash_batch.cuh` — 545-551 `qkp`/`abks`/`ksmin`/`abn`; 557 `k_dn_qk`; 640-643 `k_qsa_dec` +
  `k_attn_merge`; 669 `bdump`.
* `src/kernels/gemv.cu` — 1217 «bit-identical» у `gemv_w8s_kernel`; 1222-1300 тело; 1663-1689 `gemv_w8_ks`;
  1726-1729 сплит `gemv_w8` на 32 + остаток; 1913-1921 `gemv_w4h` -> `gemv_w4hx`; 1967-1971 сплит `gemv_w4`;
  2005-2012 сплит `gemv_w16`.
* `src/kernels/gemv_x.cu` — 192/319/408 варианты mode; 903 `gemv_w4hx`; 918-922 правило `mode`.
* `bench/w64/results/` — `n_w31`, `n_w31_fx`, `x_w31_both`, `n_w48`, `n_w48_fx`, `n_w48_moefx`, `x_w48_both`,
  `x_w61_both`, `h_w48_pfhc`, `d_w31`, `d_w40`, `e_w44`, `e_w46`, `e_w47`, `e_w48`.
* `docs/HC-EPILOGUE.md` (§1 замер, §4 «механизма порога нет»), `docs/ROW64-CEILING.md` (§0.1 граница 41/49),
  `docs/REVIEW-W64.md` (находка #2, per-device attr), `docs/WIDE64.md` (FLASH_HC_DEC_MAX).
