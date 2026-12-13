# ROW32-BUG: 33-я строка verify (row index 32) считается неверно

Статус: разбор по коду (read-only), HEAD `736d325`. Сверка с замерами лида (2026-12-14): 2x3090, PP 23/17,
c=1, warm fixture, lookup drafts, `FLASH_BLK_Q=1`.

**Кратко.** Строка 32 не «считается с ошибкой» — она **не считается вообще**. Hyper-connections (HC) в
decode-пути нарезаны на 8-строчные тайлы шаблоном не более 4 тайлов (`NT_LAUNCH`, 32 строки). При m = 33
тридцать третья строка не попадает ни в staging, ни в epilogue: `k_hcd_x`/`k_hcd_s` не пишут её partials
`P[32]`, `k_hc_mid_dec` считает по ним мусорные `h/rinv/R`, `k_hcu` не пишет `x_/xh_` строки 32. В микшер
(qkv / DeltaNet / MoE) строка 32 приходит со значением из prefill-эпохи, её argmax — это «бонусный» токен
шага (a = 32) — и он выдаётся клиенту. Класс дефекта тот же, что у `k_bmeta<<<1,32>>>`, который починил аудит
`5efbbc0`; HC аудит не тронул (в коммите поправлены только MoE, `lk_`, `k_lk_agree`, `k_vtok_lk`).

| | |
|---|---|
| Место | `src/flash/flash.cu:401-409` (`NT_LAUNCH`: `nt_ = (m+7)/8`, лестница только до `KERNEL<4>` = 32 строки); вызовы HC: `:7105 k_hcd_x`, `:7110 k_hcd_s`, `:7124 k_hcu`, `:7130/:7133 k_hcd`, `:7136 k_hcu` |
| Механизм | при m = 33 `nt_ = 5` -> ветка `else KERNEL<4>`: HC не обрабатывает строку 32 ни в down (`P[32]`), ни в up (`x_[32]`/`xh_[32]`) |
| Почему ровно 33 | при 32 строках (LMAX=31) 4 тайла покрывают ровно строки 0..31 — всё верно; строка 32 первая за пределом |
| Почему до фикса `k_bmeta` было «правильно» | `bvt[32]` не писался (0) -> сравнение `vtok[32]==otok[31]` всегда мимо -> a <= 31 -> строка 32 не выдавалась; accept ровно 31/32 = 0.96875 (замер 0.969) |
| Проба (2 строки) | `:7022` `m <= MAXM` -> `m <= 32`, `:7034` `m > MAXM` -> `m > 32`: строки 33..64 уходят в prefill-ядра HC, которые **циклятся** по 32-строчным группам |
| Боевой фикс | расширить лестницу `NT_LAUNCH` до `KERNEL<8>` (64 = MAXM); smem decode-ядер это позволяет: `k_hcd_x<8>` 33.8 КиБ, `k_hcu<8>` ~42 КиБ при static-лимите 48 КиБ |

---

## 1. Почему из замеров следует, что виновата именно строка 32

1. `k_accept_b` выдаёт в выход только `otok[r0+i]` — **собственный argmax модели**; черновики (`vtok`) лишь решают,
   сколько строк принять (`src/flash/flash_batch.cuh:331`, `:337-338`). Значит неверный **текст** может появиться
   только если неверен hidden/KV **выданной** строки; «мёртвые» черновики портят только долю приёма, не текст.
2. parity 4/4 при 32 строках и 0/4 при 33: при m = 32 последняя строка — 31, и она верна. При m = 33 у строк 0..31
   ровно тот же код-путь (все guard-ы `tok < m` для них истинны, все row-parallel ядра — по блоку на строку;
   единственное отличие — порядок fp32-сумм grouped MoE, документированный шум, а не сдвиг токенов). Значит строки
   0..31 остаются верными, а добавляется выдача строки 32.
3. KV строки 32 (позиция pos+32) не видит ни одна строка 0..31: они смотрят только ключи <= своей позиции
   (`k_qsa_dec`, `pos = rpos[t]`). Значит порча KV строки 32 не может испортить строки 0..31.
4. Вывод: неверна именно строка 32 и неверна «целиком» — её hidden на входе микшера. Остаётся найти, кто её не
   считает. В row-parallel пути такого места ровно одно — HC (раздел 2); `k_qsa_prep`/`k_qsa_dec`/`k_idx_*` — по
   строке на блок, `k_accept_b` — по сегменту, `k_bmeta` уже на MAXM (раздел 4).

---

## 2. Кандидат N1 (основной): HC decode-пути = 4 тайла x 8 строк = 32 строки

### 2.1 Макрос, который молча обрезает строки

`src/flash/flash.cu:401-409`:

```c
// launch KERNEL<NT> with NT = 8-token tiles of m rows
#define NT_LAUNCH(m, KERNEL, GRID, BLOCK, ...)                                                    \
    do {                                                                                          \
        const int nt_ = ((m) + 7) / 8;                                                            \
        if (nt_ == 1) KERNEL<1><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                            \
        else if (nt_ == 2) KERNEL<2><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 3) KERNEL<3><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                                     \
    } while (0)
```

`nt_ = (33 + 7) / 8 = 5` — срабатывает последняя ветка, запускается `KERNEL<4>`, т.е. 4 тайла x 8 строк =
строки 0..31. Комментарий «8-token tiles» честный, а вот потолок в 4 тайла остался с тех пор, как `MAXM` был 32
(`MAXM` = 32 -> 44 в `9d9739d` -> 64 в `3b6a878`; в `3b6a878` к 64 строкам адаптировали только MoE).

### 2.2 Кто из HC вызывается в шаге verify

`src/flash/flash.cu:7059-7062`, `:7104-7125` (default: `hcs_ = env_int("FLASH_HCS", 1)`, `flash.cu:3612`):

```c
    if (w.uq) {
        if (hcs) {  // split by groups (no wave tail) + one mid kernel (h, rinv, inj once, not per hcu block)
            const float* yp = ypend_ ? y_ : nullptr;
            static const int hcx = env_int("FLASH_HCDX", 9);  // staged-x HC down from m rows (0: off)
            ...
            if (hcx > 0 && m >= hcx)
                NT_LAUNCH(m, k_hcd_x, dim3(HC * HCD_GPS / HCD_GPW, (HCD_ROWS / 16 + HCDX_TW - 1) / HCDX_TW), 32 * HCDX_TW, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);   // :7105
            else
            NT_LAUNCH(m, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);                                    // :7110
            ...
            k_hc_mid_dec<<<m, 512, 0, st_>>>(hcp_, R_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr, yp, inj_, sfa);                                                     // :7118, строка = blockIdx.x: строка 32 считается по протухшему P[32]
            ...
            NT_LAUNCH(m, k_hcu, (HCU_TILES + 7) / 8, 256, w.uq, w.us, hu_, hss_, R_, w.norm, nullptr, x_, xh_, m,                                                // :7124
                      const_cast<float*>(yp), hh_pf_, rinv_pf_, tpf_p_, tpf_b_);
```

Вызывается на каждом full-attention слое trunk-а (`flash_batch.cuh:696 hc_read(L.hca, m, true)`), на MoE-ветке
(`:708 moe(L, m); :711 hc_write(m)`) и в MTP-блоке шага (`mtp_core_b` -> `hc_read(mtp_.hca, m, true)`), т.е. при m = 33 —
на каждом слое обеих стадий PP. Не-hcs ветка (`FLASH_HCS=0`) использует те же `NT_LAUNCH` (`:7130/:7133 k_hcd`, `:7136 k_hcu`)
и имеет тот же потолок.

### 2.3 Что именно теряется (код ядер)

`k_hcd_x` (`src/flash/flash_kernels.cuh:671-675`, `:693`, `:704-708`, `:759-770`):

```c
template <int NT>
__global__ void __launch_bounds__(32 * HCDX_TW, 2) k_hcd_x(...)
{
    __shared__ __align__(16) __half xs[8 * NT][HCDX_LD];      // 8*NT строк токенов, NT <= 4
    constexpr int XN = 8 * NT * 128, XIT = (XN + 32 * HCDX_TW - 1) / (32 * HCDX_TW), XC = (XIT + 1) / 2;
    ...
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            if (c0 + u < XIT && idx < XN && tok < m) {          // tok = idx >> 7 < 8*NT: строка 32 не стагируется
    ...
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m && tile_ok) { float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0; pb[g] = acc[j][0]; pb[g + 8] = acc[j][2]; }
        if (n1 < m && tile_ok) { ... }                       // максимум n1 = 8*(NT-1)+7 = 31 при NT = 4
    }
```

`k_hcd_s` (`:464-466`, `:480`, `:521-530`) — то же самое: `for (int j = 0; j < NT; j++) { const int tok = 8 * j + g; ... }`,
запись `P` только для `n0 = 8*j + 2*t4 < m` при `j < NT`.

`k_hcu` (`:958-964`, `:975-976`, `:1002`, `:1074-1099`) — up-проекция, тот, кто пишет вход микшера:

```c
    __shared__ __align__(16) __half hs[8 * NT][LOWRANK + 8];
    __shared__ float rinv[8 * NT][HC];
    ...
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);   // j < NT -> tok <= 31
    ...
                if (tok >= m) continue;
                const float xv = v[e] * (1.f / HC);
                x[(size_t)tok * H + d] = __float2bfloat16(xv);          // x_[32] НЕ пишется
                if (xh) store_xh(xh + (size_t)tok * H, d, xv);           // xh_[32] НЕ пишется
```

При `hhg != nullptr` (hcs-путь) копирование `h` тоже ограничено не `m`, а `8*NT`:
`constexpr int HV = LOWRANK / 8, HIT = (8 * NT * HV + 255) / 256;` и `if (idx < m * HV)` при `idx = tid + it*256`,
`it < HIT` -> строка 32 не копируется (тихо, без OOB).

`k_hcd` (не-hcs ветка, `:317-341`) — `act[j] = 8 * j + g < m` при `j < NT`, т.е. тот же потолок 32.

**Контраст:** prefill-ядра того же HC циклятся по 32-строчным группам и берут любое C:
`k_hcd_pf` `flash_kernels.cuh:7404` `for (int t0 = 0; t0 < C; t0 += 8 * NT) {`, `k_hcu_pf` `:8367`,
`k_hcu_pf1` `:8050` `for (int t0 = blockIdx.y * 8 * NT; t0 < C; t0 += step, buf ^= 1)`. Decode-ядра — единственные,
кто «не умеет» строку за 32-й.

### 2.4 Механизм по шагам (33 строки, warm fixture)

1. `brows()` выдаёт `rows = 1 + max(kb, L)` и `lim = L` (`flash_capi.cpp:8385-8386`); при L = 32: 33 строки, lim = 32.
2. `k_bmeta<<<1, MAXM>>>` (`flash_batch.cuh:773`) пишет метаданные всех 33 строк, включая `rpos[32]`, `bvt[32]`.
3. `trunk_b` (`flash_batch.cuh:692-716`) на каждом слое: `hc_read(L.hca, m, true)` -> `qsa_b`/`gdn_b` -> `hc_write` ->
   `moe` -> ... В `hc_read` при m = 33: `k_hcd_x<4>` считает partials только 0..31 (`P[32]` — протухшее значение из
   prefill или прошлого шага), `k_hc_mid_dec<<<33,512>>>` считает для строки 32 `R`/`h`/`rinv` по этому протухшему
   `P[32]`, `k_hcu<4>` пишет `x_[0..31]`/`xh_[0..31]`.
4. Микшер строки 32 (`gemv_w8_rows(L.qkv, x_, ...)` / `gemv_w4h(L.dn_in, xh_, ...)`) читает `x_[32]`/`xh_[32]` —
   значение, оставшееся от prefill: к текущей позиции оно отношения не имеет.
5. `head(m, otok_)` (`flash.cu:9198 gemv_w8(w, x_, H, logits_, ...)`) выдаёт argmax и для строки 32 — мусорный.
6. `k_accept_b` (`flash_batch.cuh:325-345`): `kl = min(rows-1, lim) = 32`; при полном приёме `a` доходит до 32
   (`:331` `while (a < kl && vtok[r0+a+1] == otok[r0+a]) a++`), `e[0] = a+1 = 33`, `e[1+i] = otok[r0+i]` —
   **выдаётся и otok[32]**.
7. Хост (`flash_capi.cpp:8243-8244`): `for (int t = 0; t + 1 < m; t++) q.hist.push_back(o[(size_t)j * 64 + t]);` и `q.pending = o[(size_t)j * 64 + m - 1];`
   -> мусорный токен попадает в текст (`cnt = 33`) и становится следующим pending-токеном.
8. Дальше: `k_copy_rows_b<<<..., nsg>>>(Rminb_, R_, bacc_)` (`flash_batch.cuh:756`) берёт `R_[bacc] = R_[32]`, т.е.
   мусорный residual, как вход MTP-цепочки; `k_next_b` (`:800`) кладёт мусорные MTP-драфты в `svt_`, lookup-драфты
   ищутся по истории с мусорным последним токеном -> `rows` падает до k+1, `lkstats` показывает accept 0.466 и
   `rows/step` 11.38. Отсюда и 569 tok/s.

> Важно: на 32 строках (LMAX=31) шаг покрыт ровно (4 тайла = 32 строки), и последняя строка (31) считается верно —
> поэтому 1102.8 tok/s, accept 1.000 (217/217), parity 4/4.

---

## 3. Почему до фикса `k_bmeta` всё выглядело правильно (и откуда 0.969)

`k_bmeta` до `5efbbc0` был `<<<1, 32>>>`, поэтому `bvt[32]`/`rpos[32]` никогда не писались: `bvt[32] = 0`
(изначальный memset). В `k_accept_b` сравнение `vtok[r0+32] == otok[r0+31]` всегда ложно -> `a <= 31`, и строка 32
не выдавалась вообще: её мусорный hidden оставался внутри шага, а KV-строка позиции pos+32 на следующем шаге
перезаписывалась строкой 0 (та же позиция, потому что `svp += a+1 = 32`). Отсюда ровно 31/32 = 0.96875 accept,
верный текст и 957-985 tok/s. Правка `k_bmeta` «оживила» строку 32 — и тем самым впервые вывела наружу, что
её hidden никто не считает.

**Это же и есть подпись**: 0.969 = 31/32 — ровно мёртвая последняя строка; 1.000 при 32 строках — ровно
31/31 принятых драфтов при `kl = 31`.

---

## 4. Ранжированные кандидаты

### R1. HC decode: 4 x 8-строчных тайла = 32 строки — **основной, объясняет всё**

- `flash.cu:401-409` + `:7105/:7110/:7124` (+ `:7130/:7133/:7136` для `FLASH_HCS=0`), ядра `flash_kernels.cuh:671-770`
  (`k_hcd_x`), `:464-531` (`k_hcd_s`), `:958-1099` (`k_hcu`), `:317-341` (`k_hcd`).
- Механизм: 33-я строка (index 32) не стагируется и не считается; `x_[32]`/`xh_[32]` остаются от prefill; её argmax —
  «бонусный» токен шага при `a = 32` (`k_accept_b:337-338`) и уходит в текст.
- Побочно: при `FLASH_HCS=0` (не-hcs путь) тот же m = 33 даёт ещё и OOB в shared: `k_hcu` (`:1025-1032`) пишет
  `hs[t][j]` для `t = idx / (LOWRANK + HC) < m = 33`, а `hs` — `[8*NT][LOWRANK+8]` = 32 строки; плюс
  `if (tid < m * HC) rinv[tid / HC][tid % HC]` (`:1007`) при `tid = 128..131` пишет `rinv[32]` за границу массива.
  В hcs-пути этого нет (копия `hhg` ограничена `HIT`), поэтому дефолтный арм страдает только строкой 32.
- **Патч (боевой, F1):** расширить лестницу `NT_LAUNCH` до `KERNEL<8>` (`MAXM = 64`), см. раздел 5.
- **Проба (P1, 2 строки):** отправить 33..64 строки в prefill-ядра HC, которые уже циклятся по 32-строчным группам:
  `flash.cu:7022` `const bool hcs = hcs_ && w.uq && m <= MAXM;` -> `... && m <= 4 * 8;`
  `flash.cu:7034` `if (w.uq && m > MAXM) {` -> `if (w.uq && m > 4 * 8) {`.
  Тогда m = 33 идёт через `hcd_pf2` / `k_hc_mid_pf` / `k_hcu_pf2`/`k_hcu_pf1` (любое C, `for t0 < C`), `flush_y(m)`
  выполняется (`!hcs`), и строка 32 считается. Медленнее на строку, но корректно — этого достаточно, чтобы
  подтвердить место (parity 4/4 вернётся).

### R2. Тот же потолок в не-hcs HC (`FLASH_HCS=0`) — не отдельный баг, а вторая копия

`flash.cu:7130` `NT_LAUNCH(m, k_hcd, dim3(HCD_ROWS / 16, HC), 256, ...)`, `:7136` `NT_LAUNCH(m, k_hcu, ...)`.
Поэтому `FLASH_HCS=0` **не годится** как контрольный арм при m > 32 (там ещё и OOB из R1); после F1/F2 оба пути
должны совпасть.

### R3. «Мёртвые строки» `svt_` (прошлый разбор W32-COLLAPSE, раздел 1.3) — реальный дефект, но **не** причина неверного текста

`k_lk_pick_b` при early return (`flash_batch.cuh:465`) не чистит `svt_`, а `k_next_b` (`:358-366`) перезаписывает
только `1..k`; строки `k+1..plan-1` могут нести чужие черновики. Это объясняет падение доли приёма, но не текст:
`k_accept_b` принимает только при `vtok == otok`, а выдаёт всегда `otok` (свой argmax). Чинить — отдельно;
для 41/49/61 это следующий по важности пункт после R1.

### R4. MoE non-grouped — закрыт

`flash.cu:8500-8502` `CHECK(nt <= 4, "FLASH_MOE_G=0 / FLASH_ROUTE=2 MoE paths handle at most 32 rows ...")`.
Дефолт — grouped (`k_moe_gu_g`/`k_moe_dn_g`, row lists `jrow` по MAXM), он m = 33 держит: `dn_g_smem` = 64 КиБ
на 64 строки, `flash_kernels.cuh:6963`.

### R5. Проверено и чисто (чтобы список был коротким и честным)

| узел | вердикт |
|---|---|
| `k_bmeta` / `svt_` / `bvt_` / `vtok_` | `<<<1, MAXM>>>` (`flash_batch.cuh:773`), `svt_` на слот 65 int, `bvt[t] = svt[slot*65 + j]` (`:25-29`); заполнение `for (i < L)` без 32 (`:472`) |
| `k_accept_b` | `<<<1, 32>>>` — это 32 **сегмента** (`kMaxSlots = 32`, `flash.h:180`), не строки; цикл линейный, шаг `em` = `MAXM+2 = 66`, `a <= kMaxStepOut-1 = 63` |
| KV append | `k_qsa_prep` сетка `(nqp+4, m)`, `pos = rpos[t]`, запись в `own_row(p, pos)` — по строке (`flash_kernels.cuh:1738-1845`) |
| внимание | `k_qsa_dec` сетка `(NKV, m, S)`, `t = blockIdx.y`, `pos = rpos[t]` (`:4318-4322`); `k_attn_merge`/`k_qsa_comb2` — `dim3(..., m)` |
| индексер | `k_idx_prep_b` — блок на сегмент, цикл по строкам; `k_idx_score`/`k_idx_local`/`k_idx_select` — сетка `m`; `IDX_TAIL = 128 >= 4 + MAXP = 68` (`flash.h:141`, `MAXP = 64` `:248`) |
| chain state | `svp += a+1`, `bacc = r0+a`, `k_next_b` пишет `v[0..k]`, `sv_stash`/`sv_load` копируют `MAXM` int — 32 нигде нет |
| head | `gemv_w8` по строкам; `argmax_final<<<1, m > 32 ? 64 : 32>>>` (`ops.cu:2492`) — 33 покрыто; `kH4MaxRows = 64` |

Мелкие литеральные 32, которые **не** lane-константы, но и не виноваты: `kMaxSlots = 32` (слоты), `red[32]` —
shared-редукция `block_sum` (`flash_batch.cuh:130,275`), `kXllRows = 8` (TP-обмен, у нас ngpu = 1),
`idx_local_threads()` — `rows > MAXM ? 512 : 1024` (`flash.cu:7444-7446`; комментарий «<= 32 rows» устарел, это
MAXM, и это только perf), `kv1_dec(rows > 16)` — выбор layout-а (`:428-431`), `1, 32` в `argmax_final` (потоки).
Единственный **молчаливый потолок строк** — `NT_LAUNCH` (и его MoE-копия уже закрыта CHECK-ом).

---

## 5. Патчи

### F1 (боевой, минимальный): довести `NT_LAUNCH` до 8 тайлов = 64 строки = `MAXM`

```c
// flash.cu:401-409
#define NT_LAUNCH(m, KERNEL, GRID, BLOCK, ...)                                                    \
    do {                                                                                          \
        const int nt_ = ((m) + 7) / 8;                                                            \
        if (nt_ == 1) KERNEL<1><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                            \
        else if (nt_ == 2) KERNEL<2><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 3) KERNEL<3><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 4) KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 5) KERNEL<5><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 6) KERNEL<6><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 7) KERNEL<7><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else KERNEL<8><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                                     \
    } while (0)
static_assert(MAXM <= 8 * 8, "NT_LAUNCH covers MAXM rows");
```

Замечания:

- static shared памяти хватает: `k_hcd_x<8>`: `xs[64][HCDX_LD=264]` halves = 33.8 КиБ; `k_hcu<8>` (Qwen4, `LOWRANK=320`):
  `hs[64][328]` halves = 41.0 КиБ + `rinv[64][4]` = 1.0 КиБ ~ 42 КиБ < 48 КиБ; `k_hcd<8>`: `red[8][8][32][4]` = 32 КиБ.
  Регистры: `acc[8][4] + c[8][4] + rr[8][4]` = 96 float в `k_hcu` — ждать спиллов, `__launch_bounds__(256,1)` уже 1 блок/SM;
  проверить ptxas (spill) и перф на 33/41 строках.
- MoE-сайты того же макроса (`:8536/:8547`) никогда не возьмут `nt_ > 4` из-за CHECK на `:8502`, но инстансы
  `k_moe_gu<5..8>` появятся. Если это нежелательно — отдельный макрос `NT8_LAUNCH` только для четырёх HC-вызовов.
- Проверить `k_hcd_x<5..8>`: `__launch_bounds__(32 * HCDX_TW, 2)` = 2 блока/SM; при NT = 8 smem 33.8 КиБ может уронить
  occupancy до 1 — не ошибка, только perf.

### F2 (альтернатива без роста smem/регистров): row-offset цикл в `hc_read`

Все HC-ядра row-major и независимы по строкам, поэтому 33..64 строки можно считать двумя-тремя проходами по 32:

```c
for (int off = 0; off < m; off += 4 * 8) {
    const int mm = std::min(4 * 8, m - off);
    NT_LAUNCH(mm, k_hcd_x, ..., R_ + (size_t)off * RW, hcp_ + (size_t)off * HC * HCD_GPS * HCD_ROWS, mm,
              yp ? yp + (size_t)off * H : nullptr, inj_ + off * HC);
    ...  // k_hc_mid_dec / k_hcu — те же offset-ы по R_/hh_pf_/rinv_pf_/x_/xh_/y_/inj_
}
```

Арифметика по строке не зависит от числа тайлов, поэтому результат бит-в-бит совпадёт с `KERNEL<8>` (и с 32-строчным
армом). Осторожно: `k_hc_mid_dec` передаёт в `steer_row(sa, t, ...)` абсолютный `t` — при QE_STEER нужен сдвиг.

### P2 (однострочная печать, доказывает ветку без изменения поведения)

```c
        else { if (getenv("FLASH_NT_DBG")) fprintf(stderr, "[nt] m=%d nt=%d -> KERNEL<4>\n", (m), nt_); KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__); }
```

На 33-строчном шаге даст по одной строке на каждый HC-вызов (2-3 на слой) — чего при 32 строках нет.

### W (обход на сегодня, если фикс не в этот раунд)

Держать план <= 32 строк: `FLASH_BLK_LMAX=31` (это и есть быстрый арм) или `CHECK(m <= 32, ...)` в
`batch_launch` (`flash_batch.cuh:868`) — падать громко вместо тихой порчи текста.

---

## 6. Как проверить

Арм: тот же, что у лида — 2x3090, PP 23/17, c=1, warm `repeat`, 2 запроса по 400, `FLASH_BLK_Q=1`, `FLASH_MTP_K=2`,
`FLASH_LK_STATS=1 FLASH_LK_STATS_EVERY=8`, `temperature 0`.

| арм | env | строк | ожидание |
|---|---|---|---|
| A (контроль) | `FLASH_BLK_LMAX=31` | 32 | 1102.8 tok/s, accept 1.000 (217/217), rows/step 28.4, parity 4/4 — уже измерено |
| B (баг) | `FLASH_BLK_LMAX=32` | 33 | 569.0 tok/s, accept 0.466 (34/73), rows/step 11.4, parity 0/4 — уже измерено |
| C (проба P1) | `LMAX=32` + 2 строки маршрутизации (`m <= 32` / `m > 32`) | 33 | **parity 4/4**, accept >= 0.95, tok/s 850-1050 (prefill-HC медленнее на строку) |
| D (фикс F1) | `LMAX=32` + `NT_LAUNCH` до 8 | 33 | parity 4/4, accept ~0.97-1.00, tok/s в пределах шума от A (abs(delta) < 3 %) |
| E (шире) | `LMAX=40`, `48`, `60` | 41/49/61 | parity 4/4, accept >= 0.9; tok/s растёт до knee (по `SM86-PROFILE` стоимость строки 0.424 мс — knee ~17 строк, но на warm-фикстуре широкие шаги окупаются) |

Что смотреть в логе и на что опираться:

1. `parity.py` A vs C/D — текст должен совпасть 4/4 (и с W16-референсом). Это главный гейт: `k_accept_b` выдаёт
   только `otok`, поэтому любой неверный токен = неверный hidden выданной строки.
2. `lkstats`: на C/D `accept_rate` на широком шаге должен вернуться к ~0.97-1.00 (как при 32 строках) —
   мусорный pending-токен больше не появляется, lookup-история не расходится.
3. `[nt]`-печать (P2) до фикса: на каждом 33-строчном шаге по строке на HC-вызов; после F1 её не должно быть при
   `m <= 64`. На 32 строках её нет и до фикса.
4. `q.bhist`/`blk` (или `[lkdrop] bhist`): в арме B после первого же полного приёма (a = 32) `bhist` должен
   разъезжаться с `hist.size()+1`; в C/D — нет.
5. Контрольный анти-тест: `FLASH_HCS=0` при `LMAX=32` **до** фикса должен остаться сломанным (и даже хуже — OOB
   в shared, R1), после F2 — совпасть с D. Если `FLASH_HCS=0` внезапно «лечит» 33 строки — значит причина не HC,
   и надо смотреть `k_hcd_x` vs `k_hcd` отдельно.
6. Дописать метрику `[lkstep] rows lim blk m a em[0]` (по шагу): при m = 33 и `a = 32` видно, что выдан 33-й токен
   из строки 32; в арме B он и будет первым расхождением с референсом.

Порядок: B -> C (2 строки, подтверждает место) -> F1 -> D -> E. Если C дал parity 4/4 и accept >= 0.95, а D — то же
и без потери tok/s, место закрыто; 41/49/61 после этого должны идти монотонно (их ничего, кроме HC, не ограничивает:
`kMaxStepOut = 64`, `MAXP = 64`, `em` 66 слов, `IDX_TAIL = 128`, `kMaxSlots = 32` — слоты, не строки).

---

## 7. Приложение: точные ссылки

* `src/flash/flash.cu` — 401-409 `NT_LAUNCH`; 3612-3613 `hcs_`/`hcp_` (MAXM строк); 7020-7035 `hc_read` (гейт `hcs` и
  prefill-ветка `m > MAXM`); 7059-7062 hcs-ветка; 7104-7105 `k_hcd_x`; 7110 `k_hcd_s`; 7118 `k_hc_mid_dec<<<m,512>>>`;
  7124-7125 `k_hcu`; 7130/7133 `k_hcd`; 7136 `k_hcu` (не-hcs); 7404/8050/8367 — prefill-ядра HC, которые **циклятся**;
  7444-7446 `idx_local_threads`; 8500-8502 CHECK MoE; 9198 `head` gemv.
* `src/flash/flash_kernels.cuh` — 317-341 `k_hcd`; 464-531 `k_hcd_s`; 671-770 `k_hcd_x` (675 `xs[8*NT]`, 693 `XN`,
  708 `tok < m`, 760-769 epilogue `P`); 958-1099 `k_hcu` (975-976 `hs[8*NT]`/`rinv[8*NT]`, 1002/1079 `tok = 8*j+...`,
  1093-1097 запись `x`/`xh`); 6963 `dn_g_smem`; 1738-1845 `k_qsa_prep`; 4318-4326 `k_qsa_dec`.
* `src/flash/flash_batch.cuh` — 14-30 `k_bmeta`; 320-346 `k_accept_b` (331 цикл, 337-338 `e[]`); 358-366 `k_next_b`;
  439-473 `k_lk_pick_b` (465 early return, 472 заполнение `svt_`); 688-716 `trunk_b`; 756 `k_copy_rows_b`; 773 `k_bmeta`
  запуск; 790 `k_accept_b`; 792-800 MTP-цепочка + `k_next_b`.
* `src/flash/flash_capi.cpp` — 8243-8244 `hist`/`pending`; 8254-8258 `lkrows`/`blk_full`; 8279-8386 `brows` (8385-8386
  `lim`/`rows`); 8682-8701 запуск батча.
* `src/flash/flash.h` — 141 `IDX_TAIL`; 172 `MAXM = 64`; 174 `kMaxStepOut`; 180 `kMaxSlots = 32`; 248 `MAXP = 64`.
* `docs/W32-COLLAPSE.md` — прошлый разбор: разделы 2/3 верно закрыли accept/KV/индексер, но HC не проверяли;
  раздел 1.3 («мёртвые строки») остаётся открытым и на неверный текст не влияет (см. R3).
