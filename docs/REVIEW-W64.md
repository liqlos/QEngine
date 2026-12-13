# Ревью: wide-64 (ветка `feat/w64-pp`, диф `68e7021..HEAD`)

Читал только код: `git diff 68e7021..HEAD -- src/` (10 файлов, +278/−90) и файлы в состоянии `HEAD`
(`git show HEAD:...`). Читал: `src/flash/flash.h`, `flash_kernels.cuh`, `flash_batch.cuh`, `flash_dfl.cuh`,
`flash.cu`, `flash_capi.cpp`, `flash_pp.cpp`, `flash_seq.cu`, `src/common.h`, `src/lk_budget.h`, `src/kernels/head4r.cuh`.
Ничего не запускал (read-only), ничего не собирал.

Важно про границы ревью:

* В рабочем дереве **есть незакоммиченные** правки `src/flash/flash_batch.cuh` (+1/−1) и `src/flash/flash_dfl.cuh` (+8/−16)
  (см. `git diff -- src/`). Они **не входят** в диапазон `68e7021..HEAD` и в этом ревью не рассматриваются.
* `docs/WIDE64.md` не открывал (запрещено заданием), поэтому все выводы — только из кода.
* Заявленных в задании «шести» запусков `k_moe_dn_g` в коде **четыре** (`flash.cu:8493`, `:8494`, `:8527`, `:8528`);
  других инстанцирований/запусков нет (`git grep k_moe_dn_g HEAD -- src/`). Это не ошибка, но цифру из брифа надо поправить.

---

## Находки (по убыванию важности)

### 1. БЛОКЕР — `k_bmeta` не пишет метаданные строк 32..63

`src/flash/flash_batch.cuh:771` (запуск) и `:18-29` (тело):

```cpp
k_bmeta<<<1, 32, 0, st_>>>(bseg_d_, nseg, srow, svp_, svt_, kvrb_d_, rpos_, rbase_, rslot_, bvt_, bpn_, rjb_, bseg_d_ + kBsegFo);
// ...
const int t = threadIdx.x;
if (t >= srow[nseg]) return;
rj[t] = j;
rpos[t] = svp[slot * 2] + j;
rbase[t] = kvrb[slot];
rslot[t] = slot;
bvt[t] = j >= 1 && fo[t - 1] >= 0 ? fo[t - 1] : svt[slot * (MAXM + 1) + j];
```

Почему ломается: `k_bmeta` — **единственный** писатель `rpos_` / `rbase_` / `rslot_` / `bvt_` (проверено `git grep rpos_`),
а строки он индексирует `threadIdx.x` без stride-цикла, при `<<<1, 32>>>`. В baseline `MAXM = 32`, и `m <= MAXM`
(`flash_batch.cuh:865 CHECK(nseg >= 1 && m <= MAXM ...)`) давал ровно 32 строки — совпадало. Сейчас
`MAXM = 64` (`flash.h:172`), а `k` шага ограничен `MAXP - 1 = 63` (`flash_capi.cpp:6607`, `MAXM / gmax - 1` в
`flash_capi.cpp:8394`), т.е. обычный батчевый шаг с `k >= 32` даёт `m >= 33` строк и строки 32..63
остаются от **предыдущего** запуска: `rpos` отстаёт на шаг (или мусор после смены формы/слотов), `rbase` —
чужой KV-регион, `rslot` — чужой слот, `bvt` — чужие токены. Дальше `trunk_b` считает attention/state этих строк
по чужим позициям и чужому слоту: тихо неверные логиты ровно у тех «широких» шагов, ради которых делался w64.
Ловится только сверкой чисел, падения не будет.

Проверка: на шаге с `k = 40` (`qe_step_batch`, один слот) распечатать `rpos_[t]` для `t = 31..41` (`cudaMemcpy`
`MAXM*4` байт после `batch_launch`) — у 32+ они не будут равны `base + j`.
Правка: `for (int t = threadIdx.x; t < srow[nseg]; t += blockDim.x)` (плюс `if (t < nseg)` для `bpn`)
и/или запуск `<<<1, MAXM>>>`.

### 2. БЛОКЕР — `cudaFuncSetAttribute` выставляется один раз на процесс, а не на устройство

`src/flash/flash.cu:2654-2670`:

```cpp
static void dn_g_attrs() {
    static const bool once = [] {
        const auto set = [](const void* f, size_t b) {
            cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b); };
        set((const void*)k_moe_dn_g<true, 0>, dn_g_smem<true, 0>());
...
        return true;
    }();
```

Почему ломается: `once` — статик функции, т.е. **на процесс**, а `cudaFuncAttributeMaxDynamicSharedMemorySize`
живёт у device-функции, т.е. **на устройство**. В одном процессе несколько Worker'ов — по одному на карту
(`flash_capi.cpp:637-641`: `if (!ppb) { for (int r = 0; r < ng; r++) fn(W[r]); return; }`), и `dn_g_attrs()`
вызывается из `Worker::alloc_state()` (`flash.cu:2672`), которая начинается с `CUDA_CHECK(cudaSetDevice(dev_))`
(`flash.cu:3034`). Значит атрибут получает только та карта, чей Worker первым дошёл до `alloc_full`; на картах 1..N-1
для `k_moe_dn_g<true, ...>` остаётся дефолтный лимит 48 KiB, а просится `dn_g_smem<true, *>() = 8*MAXM*16*8 = 64 KiB`
(`flash_kernels.cuh:6963`) — запуск падает с `cudaErrorInvalidValue`. `KCHK` по умолчанию выключен
(`flash.cu:583 static const bool g_kchk = env_int("FLASH_KCHK", 0);`), поэтому падение **тихое**: `part_` остаётся
от предыдущего слоя, MoE-часть строк неверна. FX-путь включается `FLASH_MOE_DN_FX` (по умолчанию = `FLASH_ATTN_CHUNK`, `flash.cu:3509`),
т.е. бьёт по режиму batch-invariance на TP=2/4; float-вариант (32 KiB) проходит и без атрибута.

Что верно: размеры совпадают с телом (`sacc_a[warp*MAXM*16 + t*16 + c]`, `extern __shared__ long long dn_smem[]` —
выравнивание 8 B, `reinterpret_cast<Acc*>` корректен), и перечислены все 8 инстанцирований, которые реально
запускаются (WF 0/1/4/5 × FX true/false; `moe_wf<1>/<4>/<5>` + fallback WF=0, `flash.cu:8519-8533`).

Проверка: на 2+ картах `FLASH_MOE_DN_FX=1` и шаг с `m >= 9` (группированный MoE) → в stderr/`cudaGetLastError`
`invalid configuration argument` на картах 1..; или просто посчитать, сколько раз выполнилось тело лямбды.
Правка: латч на устройство (`static std::atomic<unsigned> done; if (done.fetch_or(1u << dev_)) return;`)
или безусловный вызов в `alloc_state()` после `cudaSetDevice`; заодно проверять код возврата `cudaFuncSetAttribute`.

### 3. РИСК — `kLkWords = 65` при `lk_ = dalloc(64 * 4)` и `k_lk_agree <<<1, 32>>>`

`src/flash/flash.h:2482`, `src/flash/flash.cu:3750`, `:12488-12489`:

```cpp
static constexpr int kLkWords = 1 + 64;  // count + up to 64 drafts (lk_lmax_ <= MAXP - 1)
// flash.cu:3750
lk_ = (int*)dalloc(64 * 4);
// flash.cu:12488
allgather_small(reinterpret_cast<const float*>(lk_), kLkWords, lkall_, comm_, p_.rank, ctr_, st_);
k_lk_agree<<<1, 32, 0, st_>>>(lkall_, kLkWords, p_.ngpu, lk_, lkdiff_);
```

Почему ломается: (а) `allgather_small` читает **65** слов из буфера на **64** int → 4-байтовое чтение за границей
`dalloc` на каждом lookup-шаге при `ngpu > 1` (по умолчанию lookup в батче включён, `flash_seq.cu:338`);
(б) `k_lk_agree` (`flash.cu:12461-12470`) берёт `const int i = threadIdx.x; if (i < n)` при `<<<1, 32>>>` → слова 32..64
**не** перезаписываются результатом ранга 0, хотя весь смысл функции — «все ранги берут `lk_` ранга 0»
(комментарий `flash.cu:12478-12481` прямо описывает hang при расхождении: граф ветвится по `lk_[0]`, а `k_vtok_lk`
строит следующие verify-строки из `lk_[1..]`). Проявляется при `FLASH_LK_LMAX >= 32` (по умолчанию 16,
`flash.cu:3742`) — т.е. конфигом, а не дефолтом; (в) `k_lk_emit` пишет `lk[1 + i]` для `i < L`, `L <= lk_lmax_ <= 63`
→ при `L = 63` запись `lk_[64]` уже за границей 64-int буфера.

Проверка: `FLASH_LK_LMAX=40` + `ngpu=2` + длинный повтор в истории: сравнить `lk_` на рангах
(или включить `compute-sanitizer` — покажет OOB на `lk_`).
Правка: `kLkWords = 1 + (MAXP - 1)` (= 64), `lk_ = dalloc(kLkWords * 4)`, а `k_lk_agree`/`k_vtok_lk` — со stride-циклом.

### 4. РИСК — область lookup-драфтов в `em_` осталась 32 слова, а `lk_lmax_` теперь доходит до 63

`src/flash/flash.h:177`, `src/flash/flash_kernels.cuh:7352-7355`, `src/flash/flash.cu:12476`:

```cpp
constexpr int EM_DFLK = MAXM + 2 + 32, EM_WORDS = EM_DFLK + 8;   // flash.h:177
lk[0] = L; out[0] = L; out[31] = s;                             // k_lk_emit
for (int i = 0; i < L; i++) { lk[1 + i] = hd[j + 1 + i]; out[1 + i] = hd[j + 1 + i]; }
k_lk_emit<<<1, 32, 0, st_>>>(..., lk_lmax_, lk_, em_ + MAXM + 2, ...);
```

Почему ломается: `out` = `em_ + MAXM + 2` = `em_ + 66`, а под lookup-регион в раскладке отведено 32 слова
(`[MAXM+2, EM_DFLK)`; `lookup_drafts() = em_h_[MAXM+2]`, `lookup_match() = em_h_[MAXM+2+31]` — `flash.h:1047-1048`).
При `L = 31` `out[1+30]` затирает слово матча `out[31]`; при `L >= 32` — `EM_DFLK` (длину шага DFlash, `flash.cu`
читает `em_h_[EM_DFLK]`); при `L >= 39` `out[40] = em_[106]` — уже **за** выделением `EM_WORDS * 4 = 424 B`
(pinned host-память, `flash.cu:3641`). Раньше это было недостижимо: `lk_lmax_` и `rp[3]`/`rp[7]` клампились к
`MAXP - 1 = 16`; теперь — к 63 (`flash.cu:3742`, `:3757-3758`). Дефолты (16/24, регион 16/8) безопасны — это
конфиг-зависимая дыра, но её стало можно открыть именно из-за `MAXP = 64`.

Проверка: `FLASH_LK_LMAX=40` (или `FLASH_LK_RP=3,4,4,40,12,2,4,8`) и матч длиной ≥ 40 → `EM_DFLK` в `em_h_`
перестаёт быть валидным, а sanitizer показывает запись за `em_h_`.
Правка: либо клампить host-копию `L` к 30 (`std::min(lk_lmax_, 30)` и отдельный кламп для `rp[3]`),
либо расширить регион: `EM_DFLK = MAXM + 2 + (kLkWords - 1)`, а слово матча перенести в конец.

### 5. РИСК — негруппированный путь MoE обрезает строки после 32-й

`src/flash/flash.cu:402-409` (макрос), `:8498-8502`, `:8504-8516`, `:8532-8543`; тела `flash_kernels.cuh:6380-6388` (`k_moe_gu`),
`:6559-6561` (`k_moe_dn`):

```cpp
#define NT_LAUNCH(m, KERNEL, GRID, BLOCK, ...)  const int nt_ = ((m) + 7) / 8;
    ... else KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);
// k_moe_gu: for (int j = 0; j < NT; j++) { const int tok = 8 * j + g < m ? 8 * j + g : 0; ... }
```

Почему ломается: ядро шаблонное по числу 8-строчных тайлов и обрабатывает ровно `8*NT` строк, внешнего цикла по `m` нет;
`NT_LAUNCH` и `nt`-цепочки в `moe()` для `nt = 5..8` попадают в `else` → `NT = 4`, т.е. строки 32..63 не считаются
(в `acth_`/`part_` для них остаётся прошлый слой). В baseline `m <= MAXM = 32` ⇒ `nt <= 4` — ветка была недостижима.
Сейчас достижимо при `grouped == false`, т.е. `FLASH_MOE_G=0` (документированный выключатель группировки) или
`FLASH_ROUTE=2`, и `m > 32`. Это тоже «тихо неверные логиты», без падения.

Проверка: `FLASH_MOE_G=0` + батч-шаг с `k = 40` (m = 41): сравнить с `FLASH_MOE_G=9` на тех же входах.
Правка: добавить `k_moe_gu<8>` / `k_moe_dn<8>` в диспетчеризацию (или `CHECK(m <= 32)` на этом пути).

### 6. ЗАМЕЧАНИЕ — `k_vtok_lk <<<1, 32>>>` копирует максимум 32 lookup-драфта

`src/flash/flash_kernels.cuh:7375-7377`, вызов `src/flash/flash.cu:12210`:

```cpp
__global__ void k_vtok_lk(int* vtok, const int* lk, int L) { const int i = threadIdx.x; if (i < L) vtok[1 + i] = lk[1 + i]; }
if (lookup) k_vtok_lk<<<1, 32, 0, st_>>>(vtok_, lk_, k);
```

Почему ломается: `k` теперь до 63 (`MAXP - 1`), раньше ≤ 16; при `k > 32` строки `vtok_[33..k]` не обновляются и
verify-шаг считает старые токены. Дефолт (`lk_lmax_ = 16`) безопасен, но константа `MAXP` это больше не гарантирует.
Правка: stride-цикл `for (int i = threadIdx.x; i < L; i += blockDim.x)`.

### 7. ЗАМЕЧАНИЕ — `lkb::cap` «честная доля» уменьшает драфты одинокого длинного сегмента

`src/lk_budget.h:72-78`:

```cpp
const int rest = maxm - (n - 1) * (kb + 1) - 1;
if (rest <= kb) return kb;
const int share = (maxm - (n - 1) * (kb + 1)) / n;
return std::max(kb, std::min(rest, n == 1 ? rest : share));
```

Почему это замечание, а не баг: инвариант `n * (share + 1) <= maxm` выполняется (проверил алгеброй для `kb >= 0`, `n <= 32`),
`fit()` (`lk_budget.h:155-166`) всё равно подрезает сумму до `maxm`, и `batch_launch` проверяет `m <= MAXM`. Но цена:
при `maxm = 64, n = 2, kb = 1` старый `cap` давал 61 драфт, новый — 31, причём второй сегмент свои 4 строки всё равно
не отдаст → бюджет строк **недоиспользуется** (меньше драфтов на длинных lookup'ах в батче из 2+ последовательностей).
Это осознанный трейд-офф из комментария, но его стоит измерить, а не принимать на веру.
Правка/проверка: прогнать длинный повтор при `n = 2` и сравнить `emitted/step` с baseline; если просадка есть —
считать `share` по фактическим потребностям соседей (`kb + 1`), а остаток отдавать длинному сегменту.

### 8. ЗАМЕЧАНИЕ — противоречивые/устаревшие комментарии и константы вокруг изменений

* `flash.h:141`: `constexpr int IDX_TAIL = 128; // [w64] a verify writes 4 + MAXP keys past the accepted end (48 at 44 rows)` —
  при `MAXP = 64` это `68`, а «48 at 44 rows» описывает другую конфигурацию; правило `128 >= 4 + MAXP` выполняется,
  но скобка вводит в заблуждение.
* `flash.h:138-140`: текст «`32 >= 4 + MAXP` keeps every key a pooling reads» остался от `IDX_TAIL = 32`.
* `flash_capi.cpp:1526`: `// [w64] one flag per row, 65 rows` — строк `MAXM = 64`, «65» — это не число строк.
* `flash.h:177`: `EM_DFLK = MAXM + 2 + 32` — жёсткие 32 при выросшем `kLkWords` (см. п. 3-4).
* `common.h:67`: два склеенных `[w64]`-комментария в одной строке — косметика.
* `MAXP = 17 -> 64` (`flash.h:248`) увеличивает per-slot deferred-commit буферы (`conv_pend`/`rec_pend`/`ple_pend`
  в `flash.cu:3342-3347`, `flash_seq.cu:121-129`) в 3.76×; учёт памяти при этом пересчитывается из `MAXP`
  (`flash.cu:11873-11874`), т.е. константа не «залипла», но VRAM-план и потолок `MAXP` для prefill-чанков
  (`flash_main.cpp:1155`, `1187`) меняются — это надо мерить, а не считать бесплатным.

---

## Проверено и в порядке

**Сжатие строк (два прохода) в `k_jobs` / `k_jobs_p` — переполнения нет.** `flash_kernels.cuh:5988-6010`:
`pos0` накапливается по проходам, `pos = pos0 + popc(...)`; запись `jrow[j * (MAXM + 1) + 1 + pos]` при
`pos <= m - 1 <= 63` даёт максимум `64 < MAXM + 1 = 65`, `jw[j * MAXM + pos]` — `63 < 64`; счётчик `jrow[...]`
пишется один раз, после обоих проходов, значение `pos0 <= m <= MAXM`. Строки `emit()` (dense-путь, `m <= 8`) не менялись.
Буферы: `jw_ = maxjob_*MAXM*4`, `jrow_ = maxjob_*(MAXM+1)*4`, `jobs_ = maxjob_*sizeof(MoeJob)` (`flash.cu:3524-3527`),
причём `maxjob_ = max(MAXJOB, plan_groups(p_))` (`flash.cu:3512`) **не** зависит от `MAXM` — запас не изменился,
а запись идёт по одному job'у на локальную группу эксперта, а не на строку. Сумма строк проверяется до сжатия:
`flash_batch.cuh:865 CHECK(nseg >= 1 && m <= MAXM ...)`.

**`MAXM` как ёмкость слотов.** Все массивы, которые раньше были «MAXM == kMaxSlots», от роста только выиграли:
`svt_ = ns*(MAXM+1)`, `drh_ = ns*(MAXM+1)`, `bem_h_ = MAXM*(MAXM+2)`, `lpc_/lps_/lpx_/Rminb_`, `bdr_ = MAXM*MAXM`
(`flash_seq.cu:196-205, 313-336`); `kMaxSlots = 32 < MAXM = 64` (`flash.h:180`), `num_slots()` клампится к `kMaxSlots`
(`flash_seq.cu:171-182`), а `qe_step_batch` — к `MAXM` (`flash_capi.cpp:8366`) ⇒ `nseg <= 32`, переполнений нет.
Регионы `bseg_h_`/`bseg_d_` масштабируются константами `kBsegId/Fo/Mr/Words = 3..6 * MAXM + ...` (`flash.h:1505`),
`bseg_h_[MAXM + i]` при `i < 32` попадает в регион `lims`.

**Остальные 32-поточные ядра.** `k_accept_b`, `k_next_b`, `k_hist_add_b`, `k_draft0_b`, `k_bmeta_chain`, `k_step_bump_b`
индексируются **сегментом** (`nseg <= kMaxSlots = 32`) — безопасно; `k_accept`, `k_next`, `k_next_conf`, `k_hist_add`,
`k_lk_emit`, `k_conf0/upd` — `threadIdx.x == 0` с внутренними последовательными циклами. `k_pairs_map` запускается
`<<<1, 64>>>` при `m <= 64` — ровно в притирку (любое будущее `MAXM > 64` его сломает).

**Динамическая shared-память `k_moe_dn_g`.** `dn_g_smem<FX, WF>() = 8 * MAXM * 16 * sizeof(Acc)` = 64 KiB (FX) /
32 KiB (float); тело (`flash_kernels.cuh:6969-6975, 6983, 7073-7078`) индексирует `sacc_a[warp*MAXM*16 + t*16 + c]` —
ровно этот объём, `warp < 8`, `t < m <= MAXM`, `c < 16`. `extern __shared__ long long[]` даёт 8-байтовое выравнивание,
приведение к `float`/`long long` корректно. Все четыре запуска передают размер, совпадающий с аргументами шаблона
(включая `WF`), и все 8 инстанцирований из `moe_wf<1>/<4>/<5>` + WF=0 перечислены в `dn_g_attrs()`.
Статических `__shared__` массивов, которые с ростом `MAXM` перевалили бы за 48 KiB, нет: самый большой —
`k_jobs` (`ksel[256][68]` + `isel[64][8]` + `wsel` + `hitm` + `jst/jct/hl` ≈ 26 KiB).

**64-битные маски и `IDX_TAIL`.** `nf_check/take_nf/put_nf/nf_pending_`, `flash_capi::take_nf`, `bapply`,
`ppb_step`, `srv_decode`/`bg_task` (`nfa`, `rmask`) — везде `unsigned long long`; сдвиги защищены
`x + 1 >= 64 ? ~0ull : (1ull << (x + 1)) - 1` и `r0 < 64` / `off < 64`, `1ull << 64` не выполняется;
per-row флаги (`nfr_h_/nfr_d_`, `k_nonfinite(..., MAXM)`) остаются `unsigned` на строку — это не маска.
`IDX_TAIL = 128` — степень двойки, все обращения через `& (IDX_TAIL - 1)`, кольцо покрывает `4 + MAXP = 68`,
`for (int t = max(0, m - IDX_TAIL); t < m; t++)` при `m <= 64` пишет все строки; размеры/memset'ы/учёт памяти
берутся из `IDX_TAIL` (`flash.cu:2682, 2761, 6802-6804, 11175`).

**Векторизация и кратности.** `kMaxBatchRows = 64` (`common.h:67`) и `kH4MaxRows = 64` (`head4r.cuh:9`) — те же 64,
что и в baseline (`65`, ломавшее `cudaErrorMisalignedAddress`, в этот диапазон не входит); изменённые константы
`MAXM = 64`, `MAXP = 64`, `IDX_TAIL = 128` кратны 4/8. `gemv_w16/w8` режут `m` блоками по `kMaxBatchRows`
(`flash.cu:458-475`), `acth_/xh_` имеют шаг `MAXM * GRP * 2 = 16384 B` (кратен 16).

**Строковый API и `kMaxStepOut`.** `k_accept_b` пишет `e[0..a+1]`, `a <= 63` ⇒ максимум `64 < MAXM + 2 = 66`
(`flash_batch.cuh:335-338`), выходной шаг `qe_step_batch` действительно 64 (`out + i * 64`, `std::vector<int> o(nr * 64)`),
`kb <= MAXM / gmax - 1 <= 63` ⇒ `m <= 64`; `k == 64` недопустим выше по стеку (`MAXP - 1 = 63`), так что кламп
`if (a > kMaxStepOut - 1)` сегодня не срабатывает — но он **молчаливый**, и если план когда-нибудь попросит 64 драфта,
последний токен будет отброшен без лога (стоит заменить на `CHECK`).

**`static_assert` в `k_jobs`.** `NE >= 32 * TOPK` выполняется (NE = 256, TOPK = 8), strided-цикл
`for (int q = e; q < m * TOPK; q += NE)` покрывает `m * TOPK = 512` за два прохода без гонок (`(tt, k)` уникальны,
`ksel[id][tt]`/`hitm[id]` пишутся один раз).

---

## Чего я не подтвердил (не выдаю за факт)

1. Что ветка действительно гонялась на 44/64 строках: в диффе есть комментарий про «48 at 44 rows», но тестов
   в диапазоне `68e7021..HEAD` нет, а найденный п. 1 делает такие прогоны подозрительными. Поведение
   `k_bmeta` для `m > 32` я установил чтением кода, не запуском.
2. Пер-девайсную семантику `cudaFuncSetAttribute` я взял из контракта CUDA runtime (атрибут принадлежит
   device-функции), а не из эксперимента в этом ревью. Проверяется одной строкой: `FLASH_KCHK=1` + `FLASH_MOE_DN_FX=1`
   на 2+ картах.
3. `FLASH_MOE_G=0` / `FLASH_ROUTE=2` в проде не использую — степень достижимости п. 5 оцениваю только по коду.
4. Не проверял `docs/WIDE64.md` (запрещено заданием) и не сверял с ним замысел; незакоммиченные правки
   `flash_batch.cuh`/`flash_dfl.cuh` вне диапазона ревью.
