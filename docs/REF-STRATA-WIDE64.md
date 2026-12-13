# REF: Wide-64 в Strata (PR #8725) — механизм, доказательства bit-exact, цена

Референс-выжимка по одному конкретному артефакту: PR **Niko1221/Strata #8725** (`[Engine] Speculative editing fixes, Stage 3A drafter & Wide-64 CUDA verify`), открыт 2026-12-08, 5 коммитов, 26 файлов, `+4145 / -586`, автор `zacharyblasczyk`.
Задача выжимки: понять, как production-движок делает широкое окно спекулятивной проверки (T = 16..64) и заявляет о 100 % bit-exact против T = 1, и что это стоит.

**Статус артефакта (важно для доверия к числам).**

- PR закрыт, **не смержен**: 2026-12-08 закрыт как конфликтующий с `main`, переоткрыт по `/reopen`, 2026-12-09 закрыт автором как superseded консолидированным стеком **#8860** (`28fc7978f`), который «includes all 5 commits from `#8725` verbatim». #8860 тоже закрыт (не смержен), 19 235 добавлений / 98 файлов.
- В снапшоте `main` (`Strata-main`, файлы от 2026-12-12) кода из #8725 **нет**: `gdn_ab_wide_kburst_kernel`, `block_scores_wide_l8_kernel`, `dense_i8_tc_q8_multi_mmvq`, `dense_i8_tc_q8_swiz_cpasync_kernel` не находятся, а `head_bitplane_used_` остаётся скалярным `bool` (`engine/include/strata/core/verify.hpp:693`) — то есть баг, который PR объявляет P0-фиксом, в `main` жив.
- Следствие: всё ниже — **данные автора PR** (self-reported), а не проверенный код в `main`. Ревью-комментариев в PR нет (`/pulls/8725/comments` = `[]`), есть только 6 комментариев трекера про rebase/закрытие.

Источники (GitHub API, читались через `gh api`; diff — `patch-diff.githubusercontent.com/raw/Niko1221/Strata/pull/8725.diff`, 366 745 байт):

- `issues/8454` — родительский roadmap (`Qwen4-35B-A3B Open Research Roadmap & Failed-Invariant Experiments Archive`), строки Wide-64 и гарантии.
- `issues/8707`, `issues/8709` — дочерние issue (CPU-драфтер и CUDA-верификатор), в них больше чисел, чем в теле PR.
- `pulls/8725` (body), `pulls/8725/files`, `issues/8725/comments`.
- Сверка с кодом `main`: `engine/include/strata/kernels/{verify_kernels,window_limits}.hpp`, `engine/include/strata/core/{verify,draft_policy}.hpp`, `engine/src/kernels/{gdn_parity.cpp,cuda/verify_kernels.cu}`, `engine/include/strata/spec/{draft_policy,window_rule}.hpp`, `docs/DETERMINISTIC.md`, `engine/include/strata/core/lookup_default.hpp`, `tools/bench/c1json/c1json_run.py`.

---

## 1. Что такое Wide-64 у них

### 1.1 Окно верификации как единица работы

Верификатор Strata прогоняет T токенов (последний принятый + T−1 драфтов) через все слои **одним захваченным CUDA-графом**, и для каждой строки выдаёт argmax головы. Это и есть «окно». Комментарий в `verify.hpp` (строки 1–9, `main`):

```
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
```

«Wide-64» — это не отдельная фича, а **ширина окна в сборке**:

```
inline constexpr int kVerifyNarrowT = 8;                 // window_limits.hpp: the window every 0.2.7 kernel was built for
inline constexpr int kWindowMaxT = STRATA_VERIFY_MAX_T;  // 8/12/16/32/64, CMake cache STRATA_WINDOW_MAX_T
static_assert(kWindowMaxT == 8 || kWindowMaxT == 12 || kWindowMaxT == 16 || kWindowMaxT == 32 || kWindowMaxT == 64,
              "STRATA_VERIFY_MAX_T is 8, 12, 16, 32 or 64");
inline constexpr int kVerifyMaxT  = kWindowMaxT;
inline constexpr int kVerifyLongT = kVerifyMaxT > kVerifyNarrowT ? kVerifyMaxT : 2 * kVerifyMaxT;
```

То есть «Wide-64» = сборка с `STRATA_WINDOW_MAX_T=64`, где одно окно держит до 64 строк: 1 принятый токен + до 63 драфтов. Измеренные прогоны PR включают окна явно: `--draft-cap 64 --lookup-max-t 64 --lookup-sizes 16,32,48,64`, а таблицы результатов подписаны `W64`, `W48`, `W32`, `W16`.

**Про «до 128».** В коде потолок — 64, и он зашит `static_assert`-ом. 128 встречается только как **незапущенный** пункт roadmap: в секции «Consolidated Unstarted Queue» пункт «evaluate `STRATA_DF2_ATTN_MODE=causal`, `STRATA_WINDOW_MAX_T=128`» (`issues/8454`). Второе «128» в коде — это `kVerifyLongT` для узких сборок (`2 × 8 = 16`) и `kReplayWideT = kVerifyMaxT > 16 ? 16 : kVerifyMaxT` для реплея состояния при коммите. Никакой реализации T = 128 в PR нет.

### 1.2 Правило двух путей (это и есть фундамент bit-exact)

`window_limits.hpp` формулирует инвариант, на котором держится вся конструкция:

```
// The rule every user of the number follows: a window of up to kVerifyNarrowT rows runs EXACTLY the code it ran at 8
// (the same kernel instantiations, the same buffer sizes); the wider code is reached only by a window of 9..16 rows.
```

Плюс точная инстанциация по T (`engine/src/kernels/cuda/verify_kernels.cu`, `gdn_ab_body`):

```
template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
...
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
```

При `EXACT_T = true` цикл по строкам окна не имеет раннего выхода: T — параметр шаблона, тело ядра для T = 9 и для T = 64 — разные инстанциации с разным числом итераций, но **арифметика каждой строки одинаковая по построению**. Это ключ: размер окна не участвует ни в одном сокращении (reduction) по K, он только добавляет независимые строки.

### 1.3 Границы применимости Wide-64

Широкие ядра включаются не всегда, и это заявлено в комментариях PR:

- `gdn_ab_wide_kburst_kernel`: только `T = 9..64` **и** `n_embd % 256 == 0` (иначе fallback на `gdn_ab_tiled8_kernel`).
- `dense_i8_tc_q8_swiz_cpasync_kernel`: `T = 17..64`, только `sm_80+` (`binaryVersion >= 80 && ptxVersion >= 80`), с гейтом `STRATA_DENSE_I8_TC_MIN_T`.
- `block_scores_wide_l8_kernel`: `nq = 9..64`, только при `active_blocks <= 0`.
- `moe_tc_kq_*_w64`: собирается только при `STRATA_VERIFY_MAX_T > 8` и `STRATA_EXP_LAYOUTS`.

То есть «Wide-64» — это не один рубильник, а набор широких путей с явными доменами, каждый со своим fallback-ом на узкий путь.

---

## 2. Как получают bit-exact

### 2.1 Что именно сравнивают

Есть три разных уровня доказательства, и их важно не смешивать.

**(а) Уровень ядра — побайтовый `memcmp` по float.** Не допуск, не ULP-метрика: `memcmp` сырых 32-битных слов. Эталон — существующее одно-токенное ядро (или существующее узкое ядро). Тест GDN-паритета в `main` (`engine/src/kernels/gdn_parity.cpp`, секция 5):

```
// ================= 5. the verify-window kernels, T = 1..8, bitwise against the single-token kernels =================
// gdn_ab_multi and gdn_step_norm_multi are documented as bitwise `fused_gdn_ab` / `fused_gdn_step_norm` per
// token (verify_kernels.hpp). Every T from 1 to kVerifyMaxT is its own exact-T instantiation, so each is run,
// and every output and the state are compared with memcmp (not a tolerance).
```

Тест прогоняет для каждого T набор кейсов `{"verify", -1, 0}, {"verify tb", -1, T/2}, {"commit", T, 0}, {"commit tb", T, T/2}, {"commit state only", T, T}` и, при `T > 1`, **`{"commit n-1", T-1, T-1}`** — то есть частичный приём. Проверяется и то, что verify-половина **не трогает состояние** (`memcmp(st, st0)`), и что commit пишет состояние ровно после n токенов. Обратите внимание: в `main` этот тест покрывает `T = 1..kVerifyMaxT`, то есть в 8-строчной сборке — только до 8; широкие T = 9..64 покрываются тестами, которые добавляет PR.

**(б) Уровень ядра в PR — те же `memcmp`, но для T = 17..64.** Пример из `engine/tests/cuda/dense_i8_tc_test.cpp` (новый блок, 216 строк):

```
auto chk = [&](const char* part, const float* d_ref, const float* d_got, const float* d_gr, int nrows) {
    ...
    if (std::memcmp(hr.data(), hg.data(), hr.size() * 4) != 0 ||
        std::memcmp(hr.data(), hgr.data(), hgr.size() * 4) != 0) {
        std::fprintf(stderr, "FAIL q8_multi 0-ULP %s/%s T=%d\n", tag, part, T); std::exit(1);
```

Сравниваются: (1) фьюженный мульти-выход против раздельных вызовов `dense_i8_tc_mmvq`, (2) ленивый вызов против **3 реплеев захваченного CUDA-графа**. T ∈ `{17, 24, 32, 33, 48, 64}`. То есть проверяется сразу и арифметика, и детерминизм графа.

**(в) Уровень модели — только token ids.** «100 % bit-exact vs T = 1» в PR — это **идентичность последовательности токенов**, а не логитов. Инструмент:

```
# tools/bench/c1json/c1json_run.py
# --ref: the ids of the same prompt in an earlier results file (the plain run); `identical` says whether this run's ids
# equal them (and the first differing index).
```

Эталон — `plain_t1.json`, прогон с T = 1. Заявленные результаты: `14/14 (100%) identical=True` на 14 промптах `c1json`; `512/512` bit-exact в 10/10 парных ABBA; `48/48` и `128/128` для non-greedy bitplane.

Отдельно про «400-case tier-1 set»: это не 400 кейсов, а **400 токенов**. В PR #8684 (соседний, того же автора) формулировка точная:

```
- **Tier 1 (0-ULP Bit-Exact):** Unset defaults (`400/400` exact greedy tokens vs `main`) ...
- **400-token pure token-ID greedy parity vs `main` (`7f7dda380`, `UD-Q4_K_XL`):**
  - Unset default (`PR` vs `main`): **`400/400` identical token IDs (`first_diff=None`)**
```

То есть Tier-1 = «400 сгенерированных жадных токенов совпали до последнего, `first_diff=None`», а Tier-2 — набор needle/KLD-гейтов (`9/9` needles, KLD `0.541`). В #8725 эквивалент Tier-1 — 512 токенов на 3 нагрузках + 14 промптов.

### 2.2 За счёт чего достигается равенство

Общий приём один и он повторяется в каждом широком ядре: **ширина окна T — это внешняя, параллельная размерность; сокращение идёт только по K (или по блокам KV), и порядок этого сокращения сохраняется байт-в-байт.** Меняются только упаковка данных, префетч и раскладка по варпам.

Цитаты из diff #8725 (это и есть «механизм»):

1. GDN α/β (`verify_kernels.cu`, новый `gdn_ab_wide_kburst_kernel`):

```
// Wide K-burst GDN alpha/beta kernel (T = 9..64, n % 256 == 0): stages 8*256=2048 floats of X per sync across 4 tokens
// (bank-conflict-free xor-4 float4 SMEM, 100% coalesced global loads) and prefetches 8 BF16 uint4 weight chunks per warp
// in parallel before __syncthreads() (1 barrier total for n=2048). Preserves exact lane-order fmaf chain and warp
// butterfly of gdn_ab_body (0-ULP bit-exact, STACK:0 LOCAL:0 on sm_86/sm_120, portable to sm_75..121 and HIP).
```

В коде это видно буквально:

```
a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
...
for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
```

Порядок `fmaf` и бабочка `xor 16→8→4→2→1` — те же, что у одно-токенного `gdn_ab_body`. Один варп = одна выходная строка (gate или beta), поэтому число токенов в блоке (`BN = 4`, `blockIdx.y`) на арифметику строки не влияет вообще.

2. QSA block scores (`qsa_select.cu`, `block_scores_wide_l8_kernel<CTA_Q, TS_KB>`):

```
// ===== preserves exact 0-ULP bit-for-bit FP32 reduction tree of block_scores_kernel / block_scores_multi_kernel
// Each lane k8 holds float4 indices {k8, k8+16, k8+8, k8+24}, matching xor-16 then xor-8 levels identically.
```

Здесь тоньше: раньше 8 долей одной dot-продукта лежали в одном варпе по индексам 0..7, теперь — по «страйд-раскладке» `{0,16,8,24}`, специально подобранной так, чтобы уровни `xor 16` и `xor 8` свернулись в том же порядке. Плюс `wide_l8_part4` сохраняет группировку `(p0+p1)+(p2+p3)`, а не `((p0+p1)+p2)+p3`. Это ровно тот класс ошибок, из-за которого «широкий» кернел обычно и даёт 1–2 ULP.

3. Dense Q8_0 INT8 TC (`dense_i8_tc.cu`, `dense_i8_tc_q8_swiz_cpasync_kernel`):

```
//   - Exact 0-ULP bitwise identity to dense_i8_tc_q8_smem_bm32_kernel (KW=2) & dense_i8_tc_q8_smem_kernel (KW=8)
```

4. MoE `down` (`moe_tc_kq_w64.cuh`):

```
// XOR-swizzled s_xq4 + half2 s_dx, and coalesced float4 union-SMEM epilogue (lock-free, 0 atomicAdd,
// <=19 KiB SMEM, 0-ULP bitwise exact to base spec).
```

5. Детерминизм **плана**, а не только арифметики (`moe_tc_kq_build_tiles_kernel`):

```
// Stage 0: 1-CTA O(1) deterministic tile descriptor builder (0 atomics, 0 extra VRAM).
// ... (and optional compact `cold_grp_idx[]` for hot/cold modes; 0 extra VRAM, 0 global atomics, 100% CUDA-Graph safe).
```

Это важный, обычно пропускаемый пункт: даже разбиение работы на тайлы делается **одним CTA через префиксную сумму без атомиков**, чтобы при одном и том же входе порядок обхода тайлов был одинаковым. Атомарный `atomicAdd` в планировщике дал бы недетерминированный порядок → недетерминированную раскладку → другие последние биты.

### 2.3 Где они 0-ULP **не** держат и принимают дрейф

Это самое ценное место для нашей задачи. «100 % bit-exact» — это **про токены**, а не про логиты, и в двух путях дрейф официально допущен и измерен.

**(i) MoE W64 TC (mode=1 All-TC / mode=5 compact cold grid).** Тест `moe_w64_tc_test.cpp` сравнивает с `STRATA_MOE_W64_TC=0` не побайтово, а по `rel_rms`:

```
const double rel_rms = std::sqrt(sum_sq_d / std::max(sum_sq_r, 1e-12));
... if (!det || n_nan > 0 || rel_rms > 2e-3) { FAIL ... }
// Compact cold grid (mode=5) must be 0-ULP bitwise identical on pure-cold (ntiles=0, 256 cold groups!)
const bool exact_cold = (case_id == 1 && bm[0] == '5') ? (std::memcmp(bo0.data(), bo1.data(), nel * 4) == 0) : true;
```

То есть: hot-часть — допуск `rel_rms ≤ 2e-3`; побайтовое равенство требуется **только** для чистого cold-случая (256 групп, `ntiles = 0`). При этом PR заявляет `512/512` bit-exact токенов и Tier-2 гейт `NEEDLE_16K 64/64 exact`, `W64 top-20 KLD weighted mean 3.03e-04 <= 1e-3`.

**(ii) QSA 3-out при малом `n_out`.** В том же тесте `dense_i8_tc_test.cpp`:

```
chk_qsa("y0", dr0, dg0, dgr0, n0, true);   // exact
chk_qsa("y1", dr1, dg1, dgr1, n1, false);  // tolerance 1e-4 max_abs
chk_qsa("y2", dr2, dg2, dgr2, n2, false);
```

Комментарий рядом: `// Verify non-0-ULP QSA 3-out (n_out < 4096 at T=48,64): blocked when !nv8211_current(), accurate + graph-deterministic when enabled.` То есть для `wk`/`wv` (512 выходов) при T = 48/64 допускается `max_abs ≤ 1e-4`, и такой путь заблокирован без opt-in.

**Вывод (инференс, но хорошо подтверждённый):** их «bit-exact» — это **инженерная пирамида**: 0-ULP там, где это даётся структурно (сокращения по K с сохранённым порядком), допуск + качественные гейты там, где выгода TC-пути больше, чем риск (MoE), и token-id-паритет как финальный арбитр. Заявление «100 % bit-exact vs T=1» истинно только в смысле «на этих 512 токенах / 14 промптах токены совпали».

---

## 3. Строки, графики, стоимость

### 3.1 Сколько графов и каких форм

Графы захватываются **по одной форме на каждую ширину окна**, лениво, при первом использовании (`verify.hpp`, `main`):

```
cudaGraphExec_t exec_[2][strata::kernels::kVerifyLongT + 1] = {};
cudaGraphExec_t exec_nr_[2][strata::kernels::kVerifyLongT + 1] = {};   // #871: the doorbell variant of a stage ...
bool launched_[2][kVerifyLongT + 1] = {}, launched_nr_[2][kVerifyLongT + 1] = {};
```

Измерение `[2]` — это две моды (`sel_long_` / `ar_off_`, т.е. long-selection и attention-readoff), `_nr_` — вариант с «дверным звонком» для полностью резидентного этапа. Итого банк до `4 × 65 = 260` исполняемых графов для одной последовательности в Wide-64 сборке, плюс отдельный commit-граф, плюс (для `--batch`) графы раскладок строк в `std::map<std::vector<int>, cudaGraphExec_t>` с LRU (`batch_graph_limit_`).

API захвата: `record_window(int T, cudaStream_t, ...)` — одна функция на T; `capture_all()` («Capture every window size and the commit graph now»); `linear_graph_ready(int T)`; `--lookup-max-t` умеет «capture the T-token window graph now instead of on first use». При нехватке VRAM: «a window size whose graph does not fit used to end the engine ("verify: instantiate: out of memory"); a freed size is captured … evicting the graphs of the other window sizes, largest first (#3702)». Issue #8707 называет это `capture_oom_` и говорит про «conservative CUDA-graph lookup ladder (`{16, 32, 64}` respecting `capture_oom_`)».

Внутри графа окна — **все 48 слоёв** плюс голова; поэтому «per-window cost» — это стоимость полного прохода модели по T строкам.

### 3.2 Как выбирается ширина окна

Не AIMD и не фиксированная лестница. Решает `DraftPolicy` (`engine/include/strata/spec/draft_policy.hpp`), сравнивая **ожидаемые принятые токены на миллисекунду**:

```
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times per window size (EMA; sizes not seen yet are scaled from seen ones by a prior shape), so the policy adapts
// to the machine and the context length. It only chooses which drafts to verify: the output is unchanged.
//
// Window sizes: every size from 1 to max_t is allowed unless set_sizes() narrows them. A size the verifier cannot
// hold (its window graph found no VRAM) is dropped with disable(); a lookup or chain then takes the largest allowed
// size that fits its proposal (--lookup-max-t: a few long lookup sizes, each its own window graph).
```

Дополнительные гейты, сужающие T на раунде: `--spec-min-p` (остановиться на первом драфте с вероятностью ниже порога), `--draft-conf` (окно DFlash2 кончается там, где произведение вероятностей падает ниже порога), `STRATA_SPEC_COST=1` (cost-aware MTP-окно), `--lookup-sizes`. Дефолт `--lookup-max-t` = 12 и только для узкой 8-строчной сборки (`lookup_default.hpp`: `narrow_window && !metal && serve && !batch && !dflash2 ...`), иначе 0.

**Отдельно и очень важно:** у них есть прямой механизм «заморозить окно», потому что ширина окна сама по себе влияет на вывод (см. §5):

```
// Fixed costs (repeatable output): a different window is a different batch for the verifier, so two runs whose measured
// round times differ can choose different windows and print different tokens.  set_fixed_costs() replaces the measured
// costs by a table that never changes (no EMA update, no first-use probe, no stale-size retry); the token statistics keep
// learning, so the same tokens give the same windows on every run.
```

Это то же, что `--deterministic` / `STRATA_SPEC_FIXED=1` / `STRATA_SPEC_FIXED_TABLE="T1,T2,..."`.

### 3.3 Стоимость: сколько стоит окно T=64

Все числа — RTX 5090 (`sm_120`), CUDA 13.0, `Qwen4-35B-A3B` `UD-Q4_K_XL`, `--kv int8`, 32K контекст, если не сказано иное.

**До PR** (`main` `7f7dda380`), из `issues/8709` §2 — профиль `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` при `STRATA_VERIFY_PROFILE` **unset** (важно: `STRATA_VERIFY_PROFILE=1` отключает `sh_fork`, `df_branch_`, `fuse_*`, т.е. инструментированный профиль искажает картину):

```
At `32K` context (`P_32K.tokens`, `95` pure `T=64` windows), wall time is **`15.69 ms/round`** (`1,616.5 ms / 103 rounds`)
with **`22.011 ms/win`** summed across overlapped streams (`~6.3 ms` hidden by stream overlap)
```

| Бакет (`32K`, на одно окно W64) | мс | доля |
|---|---:|---:|
| MoE routed HOT (TC) | 5.020 | 22.8 % |
| MoE routed COLD (DP4A) | 4.452 | 20.2 % |
| Dense projections (Q8+BF16 TC) | 3.556 | 16.2 % |
| GDN | 2.150 | 9.8 % |
| Hyper-Connections (`gr_wide`) | 2.032 | 9.2 % |
| QSA (select + attn + append) | 1.694 | 7.7 % |
| Shared expert | 0.975 | 4.4 % |
| LM head (Q6_K bm64) | 0.466 | 2.1 % |
| MoE router / plan / combine | 0.389 | 1.8 % |
| DFlash2 + прочее | 1.277 | 5.8 % |

Внутри GDN на T=64 видны составные части: `gdn_ab_tiled8_kernel` 1.173 мс, `gdn_step_w64_pipe` 0.569 мс, **`gdn_step_commit_layers` 0.214 мс**, `gdn_conv_l2_multi` 0.17 мс. То есть **коммит состояния — около 0.21 мс, ~1 % окна** (см. §4).

**После PR** (тот же 32K, `wide_edit_32k`, 12 окон W64), таблица из тела PR:

| Бакет | `main` | PR | Δ | Спиллы (`sm_86` и `sm_120`) |
|---|---:|---:|---:|---|
| Routed MoE W64 (`mode=1` 1-launch All-TC) | 10.974 мс/окно | **6.723** | −4.251 (1.63×) | `STACK:0, LOCAL:0` |
| Dense Q8_0 multi-out | 2.656 | **1.624** | −1.032 (1.64×) | `STACK:0, LOCAL:0` |
| GDN `gdn_ab_wide_kburst_kernel` (0-ULP) | 1.160 | **0.276** | −0.884 (4.20×) | `STACK:0, LOCAL:0` |
| QSA `block_scores_wide_l8_kernel<64,32>` (0-ULP) | 0.720 | **0.243** | −0.477 (2.97×) | `STACK:0, LOCAL:0` |
| **Итого трекнутый W64 decode** | **18.333** | **11.730** | −6.603 (1.56×) | 0 новых |

Дальше по стеку: `10.866 ms/win` вместе с #8684; **`10.047 ms/win`** в тройном стеке `v0.2.29 + #8684 + #8725 + #8737` — это и есть строка roadmap «`10.05 ms/win` 32K `T=64` CUPTI verify».

E2E-эффект по ширине окна (paired ABBA, `UD-Q4_K_XL`, W64):

| Нагрузка | `main` | PR | Δ |
|---|---:|---:|---:|
| `json_edit_1.2k` (W64) | 1 882.2 tok/s | 2 117.3 | +12.49 % |
| `wide_edit_32k` (W64) | 1 453.6 | 1 631.0 | +12.20 % |
| `wide_edit_2.5k` (W64) | 1 002.7 | 1 163.5 | +16.0 % |
| `wide_edit_2.5k` **W48** | 1 013 | 1 150 | +13.5 % |
| `wide_edit_2.5k` **W32** | 987 | 1 153 | +16.8 % |
| `wide_edit_2.5k` **W16** | 697 | 699 | **+0.4 %** |

W16 не ускоряется — и это согласуется с доменами ядер (`T = 9..64` для `gdn_ab`, `T = 17..64` для dense TC, `nq = 9..64` для QSA): на T = 16 широкие пути либо не включаются, либо дают мало.

**Арифметика цены (мой расчёт по их числам, не цитата).** 11.73 мс на окно W64 = 0.183 мс на строку. При 1 631 tok/s на `wide_edit_32k` один токен стоит 0.613 мс. Значит широкая проверка строки в ~3.3× дешевле последовательного декода той же строки — ровно потому, что плотные веса читаются один раз на 64 строки, а не 64 раза. Это и есть весь экономический смысл Wide-64.

Про число окон в прогоне: на 2.5K контексте было **7** окон W64, на 32K — **95** из 103 раундов. То есть политика на коротком контексте почти не берёт широкие окна (короткие lookup-совпадения → маленькое T), а на длинном — берёт почти всегда.

---

## 4. Состояние и откат

### 4.1 Что реализовано (в движке, не в PR)

Механизм в `main`, и он довольно элегантный — не «снапшот состояния», а «состояние не трогаем + реплей принятого префикса». `verify_kernels.hpp`:

```
// The GDN recurrence is the one piece of state that cannot simply be overwritten by the next window, so its
// kernels come in two halves:
//
//   * the verify half reads the conv history and the recurrent state, runs all T tokens in order (bitwise the
//     single-token kernels' arithmetic per token) and writes ONLY the per-token outputs - the state is left
//     untouched;
//   * the commit half, launched once acceptance is known, replays the first `n_keep` tokens from the inputs the
//     verify half stored and writes the state.  Rejected tokens therefore never touch the state and there is no
//     snapshot of the 113 MB recurrent state to keep.
//
// Everything that varies per window (token ids, `n_keep`) is read from DEVICE memory so the kernels can be captured.
```

Полная картина состояния — `verify.hpp`:

```
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
```

Разбор по пунктам запроса:

- **Что чекпойнтится на окно:** ничего из 113 МБ рекуррентного состояния. Хранятся *входы* окна (conv-входы, gate/beta, z, h — то, из чего commit может пересчитать) + снапшот «хвоста» ключей индексёра + снапшот PLE-истории. Для батчевого/конвейерного пути с отложенным коммитом есть отдельный save-граф: «a save graph copies those rows (each GDN layer's conv and recurrence inputs, each QSA layer's raw indexer keys, the PLE history snapshot) to the group's own rows».
- **Что реплеится при частичном приёме:** первые `n_keep` строк, `n_keep` приходит из device-памяти, чтобы граф оставался захватываемым. Для длинных окон есть отдельное ядро `gdn_state_replay_kernel<kReplayWideT>`, `kReplayWideT = min(16, kVerifyMaxT)`, с комментарием `// no outputs (the commit): the state only` — то есть при T = 64 коммит идёт пачками по ≤16 строк (это и есть `gdn_step_commit_layers` 0.214 мс).
- **KV-кэш:** окно **дописывает** K/V и ключи индексёра на все T позиций сразу (никакого отката «в минус»), а на коммите хвост ключей индексёра восстанавливается из снапшота и принятые ключи дописываются заново — потому что отвергнутый ключ мог лечь в слот, который ещё нужен текущему блоку. K/V за принятым префиксом просто перезаписываются при повторной обработке этих позиций. Отдельный `append<false>` в профиле — 0.234 мс.
- **Тест на частичный приём есть:** кейс `{"commit n-1", T-1, T-1}` в `gdn_parity.cpp` (см. §2.1) плюс проверка, что verify-половина не изменила состояние.

### 4.2 ReplaySSM из roadmap — **не** реализован

В `issues/8454` (обновлён под `v0.2.29` / `0.1.77`) `ReplaySSM` лежит в секции «Consolidated Unstarted Queue»:

```
- **Speculative-tree deferred GDN state replay (`ReplaySSM`, `arXiv:2610.13778`):** keep initial state `S_0`
  read-only during verify, buffer compact accepted `(P, K_a, U_a)` factors, and flush only accepted tokens
  (`0.00 ms` commit on non-flush rounds).
```

«Unstarted» здесь значит именно «не начато». В #8725 нет ни `P/K_a/U_a`, ни flush-а — PR вообще не касается состояния (его diff не трогает ни `commit`, ни `gdn_step_commit_layers`). Разница принципиальная: их текущая схема **платит реплей** (~0.21 мс на 32K T=64, ~1 % окна), а ReplaySSM обещает `0.00 ms` на непустых раундах за счёт буферизации компактных факторов.

Промежуточная, экспериментальная версия такой идеи в `main` всё же есть — но она не про широкое окно:

```
/// Experimental deferred GDN state, one independently owned record per value head. Zero-initialize before use.
/// Rank-one expansion changes FP32 rounding; validate error and performance against the ordinary recurrence.
...
/// Self-committing, exactly one row per group. Input, output, states and records must not overlap.
```

`GdnDeferredHead { count; g[8]; k[8][128]; delta[8][128]; }` + `gdn_deferred_flush()` — это буквально «буферизуй компактные факторы и сбрось только принятое», но: (а) rank-one разложение **меняет округление FP32** (сказано в комментарии), (б) `exactly one row per group` — на T = 64 строк в окне это не натягивается. Так что для Wide-64 откат остаётся «state-untouched + replay-commit».

---

## 5. Что применимо к нашей проблеме near-tie расхождений

Главный вывод: **у них та же проблема, и они её не «решают», а ограничивают и измеряют.** Три места, где это сказано прямым текстом.

### 5.1 Ширина окна официально признана «другой батч»

`docs/DETERMINISTIC.md` (это `main`, документация движка, не PR):

```
By default two runs of the same prompt with the same settings can give different words after a while. Two things decide it,
and both follow timing:

- **Where an expert runs.** ... The CPU and the card do not give exactly the same last digits. The difference is tiny (top
  scores of about 20.7 against 20.6 in the measured case), but a close choice between two words can flip, and everything after
  it changes.
- **How many words are checked at once.** The speculative-decoding policy picks the size of each verify window from the round
  times it measures, and a different window is a different batch for the verifier.
```

И в `draft_policy.hpp`: «a different window is a different batch for the verifier, so two runs whose measured round times differ can choose different windows and **print different tokens**». То есть в их собственной модели мира ширина окна — такой же источник near-tie флипов, как и место исполнения эксперта.

### 5.2 Их собственный guardrail: один промпт ничего не доказывает

В roadmap, в разделе про Track B (NVFP4/FP8):

```
Guardrail: never gate Track B on a single-prompt zero-flip check on `P_32K` (two unmodified baselines disagreed on a
near-tie argmax `760 <-> 27775`).
```

Это ровно наш случай: **два неизменённых билда** разошлись на near-tie argmax. Значит «у нас на структурном тексте всё совпало» не является доказательством корректности, и наоборот — расхождение на free-form тексте не обязательно означает баг в широком окне.

### 5.3 Эмпирика малой ширины: 3 из 100 запросов

`docs/INTEL_ARC.md`, про `--pipeline-windows 2` на двух Arc B-серии:

```
The answers are those of a serial `--spec 2` run (100 of 100 agent requests); a serial `--spec 4` run differs in a rare
near-tie (3 of 100).
```

`--spec 2` → окно T = 3, `--spec 4` → T = 5. Разница в **две строки** окна даёт 3 % расхождений на агентских запросах. Оговорка: авторы не утверждают, что причина именно T — в слое-сплите могли сыграть и размещение экспертов, и порядок окон. Но порядок величины показателен, и он согласуется с нашей картиной «структурный текст совпадает, free-form плывёт».

### 5.4 Что из их практики стоит перенести (по убыванию полезности)

1. **Диагностика по ядрам, а не по тексту.** У них критерий приёмки — `memcmp` float-буфера на каждом T из домена (`17, 24, 32, 33, 48, 64`), причём против **раздельных вызовов того же ядра**, и отдельно против **3 реплеев захваченного графа**. Это отделяет «арифметика зависит от T» от «граф/PDL недетерминирован» — две разные болезни с одинаковым симптомом (near-tie флип). Нам это даёт готовый рецепт: для каждого подозрительного ядра (MoE gather, GDN scan, KV append) снять `memcmp` при T = 1 и при T = 64 на одном и том же входе, а не сравнивать тексты.

2. **Правило «T не участвует в сокращении».** Если в нашем MoE эксперты собираются по строкам окна (union экспертов на окно, как у них: «the union of the T tokens' missed experts on the CPU»), то любая группировка/сортировка/редукция по этому union делает арифметику строки зависящей от T. У них это закрыто «1-CTA deterministic prefix sum … 0 global atomics» — то есть план детерминирован, а арифметика строки от плана не зависит.

3. **Точная инстанциация по T.** `template <int MAX_T, bool EXACT_T>` + `if (!EXACT_T && t >= T) break;` — компилятор не может «оптимизировать» цикл по-разному для разных T, потому что T — константа шаблона. Это дешёвая и очень эффективная мера против дрейфа, вызванного unroll/векторизацией.

4. **Три уровня гейтов вместо одного.** 0-ULP там, где достижимо → допуск (`rel_rms ≤ 2e-3`, `max_abs ≤ 1e-4`) там, где выгода TC больше риска → token-id паритет + KLD (`3.03e-04 ≤ 1e-3`) + needles (`64/64`) как финальный арбитр. У нас, судя по симптому, гейт только один (сравнение текста), поэтому не видно, где именно теряются последние биты.

5. **Заморозка расписания как отдельный режим.** `--deterministic` (`STRATA_SPEC_FIXED=1`) фиксирует таблицу стоимостей, чтобы окно выбиралось одинаково в каждом прогоне. Это не чинит арифметику, но убирает целый класс «плавающих» расхождений и делает воспроизводимой отладку. Для нашего движка с 64-строчным окном это буквально «зафиксируй T» на время сравнения с T = 1.

6. **Осторожность с формулировкой «bit-exact».** У них она означает «токены совпали на N токенах», при этом в MoE допускается `rel_rms 2e-3`. Если мы пишем «bit-exact», надо указывать: по логитам или по токенам, на каком корпусе, какой длины, и какой допуск на промежуточных ядрах.

---

## 6. Чего в PR нет / не проверено

### 6.1 Пробелы в доказательствах

- **Нет end-to-end сравнения логитов T=1 vs T=64.** Всё, что есть: token-id паритет (`512/512`, `14/14`, `48/48`, `128/128`) + `memcmp` на уровне отдельных ядер. Промежуточные тензоры (после MoE, после GDN, после головы) на уровне модели никто не сравнивал. То есть «0-ULP» доказано для 4–5 ядер и не доказано для композиции.
- **Гейт «512/512» слаб для near-tie.** 512 токенов на трёх нагрузках (`json_edit_1.2k`, `wide_edit_32k`, `wide_edit_2.5k`) — небольшая выборка; вероятность наткнуться в ней на near-tie с зазором < 1e-3 мала. Их же собственный guardrail (§5.2) говорит, что на `P_32K` два неизменённых билда расходятся — а `P_32K` в списке проверок #8725 нет.
- **MoE TC проходит по допуску, а не по битам.** `rel_rms ≤ 2e-3` на hot-части при заявленном «0 новых спиллов» — единственное место, где «bit-exact» держится только статистикой. Никакого анализа «сколько near-tie флипов даёт `rel_rms 2e-3`» в PR нет.
- **Нет per-T таблицы стоимости.** Замеры стоимости есть только для T = 64 (`11.730`, `10.866`, `10.047 ms/win`). Для T = 16/32/48 есть только E2E tok/s в трёх строках ABBA-таблицы. Заявка «paired ABBA GPU measurements … at `T=16, 32, 48, 64`» в acceptance-гейте не подкреплена таблицей `ms/win` по T.
- **«128» не измерялся и не реализован** — только пункт в unstarted queue.

### 6.2 Пробелы в железе и окружении

- Физически исполнялся **только RTX 5090** (`sm_120`, CUDA 13.0). В разделе «Not run» прямо: `Physical sm_75/sm_80/sm_86/sm_90/sm_121 GPU execution`. Для `sm_86`/`sm_120` есть только компиляция и анализ спиллов (`CMAKE_CUDA_ARCHITECTURES="86-real;120-real"`, `tools/check_cuda_spills.py`, `STACK:0, LOCAL:0`).
- Community hardware receipts (RTX 3090 / 4090 / 5080 / DGX Spark) — незакрытые чекбоксы `[ ]`.
- CI (HIP/ROCm, Metal, SYCL, MSVC `/W4`, CUDA 12.x) — тоже `[ ]`.

### 6.3 Пробелы в цифрах производительности

- Нет оккупанси/занятости SM по новым ядрам, кроме косвенного: MoE — «`<=19 KiB SMEM` → 4–6 CTAs/SM», QSA wide — `__launch_bounds__(CTA_Q * 8, 1)` (минимум 1 CTA/SM), GDN kburst — `r=80`, 32 KiB static SMEM, `__launch_bounds__(256)`. В профиле `main` видны `r=108`/`r=126` у `moe_tc_kq_*`, но это до-PR состояния.
- Причина потолка 64 сформулирована только как `static_assert` и как «lifting `lfuse_on(n)` above 8 breaks existing `sh_w64_tc` gate fusion at `T>=24`». Прямого объяснения «почему не 128» нет. Структурно (мой инференс) 128 упирается в три вещи: (1) `static_assert(kWindowMaxT == ... || 64)`; (2) таблицы per-row указателей, передаваемые аргументами ядра, с ассертами `sizeof(GdnGroups) <= 2048` / `sizeof(GdnConvGroups) <= 2048` — при T = 64 это ~1.5 КБ, при T = 128 уже ~3 КБ, т.е. лимит параметров ядра пробивается; (3) `plan_block_cap` = 1024 при `kWindowMaxT = 64` и `kPeerPlanCap = kWindowMaxT * 10`.
- `kReplayWideT = 16` означает, что коммит при T = 64 идёт несколькими запусками; вклад коммита в стоимость окна нигде не выделен, кроме 0.214 мс в CUPTI-профиле.

### 6.4 Что вообще не проверялось по существу

- **Взаимодействие с MoE expert gather как таковым.** «Cold-expert coalescing» в roadmap до сих пор числится в «Remaining lossless `sm_80+`/`sm_120` targets» — то есть это **не сделано**. В PR сделано другое: `mode=1` «1-launch All-TC eliminating 80 cold DP4A launches/window» и `mode=5` «compact `cold_grp_idx` grid» — коалесинг *запусков* и *групп*, а не коалесинг чтения весов холодных экспертов. Различие важное: launch-коалесинг убирает оверхед запуска, но не меняет трафик весов. (Формулировку «не сделано» я отношу к чтению весов; возможно, автор считает `mode=5` и есть «coalescing» — в roadmap пункт оставлен, значит нет.)
- **KV append/rollback внутри широкого окна** не тестировался отдельно: тесты PR покрывают проекции, MoE, dense TC, QSA-scores и head-bitplane. Корректность «отвергнутый ключ мог лечь в слот, нужный текущему блоку» проверяется только e2e-токенами.
- **Non-greedy (T > 0) паритет** покрыт узко: `--temperature 0.6 --top-p 0.95 --seed 42`, `48/48` и `128/128` совпадений с `bp=0`. Это проверка фикса битплана, а не полный стохастический паритет; в roadmap «Coupled `T > 0` speculative parity & lookahead overlap» (позиционно-сидированный coupled Gumbel-Max) до сих пор в unstarted queue.

---

## 7. Сводка (для быстрого чтения)

| Вопрос | Ответ |
|---|---|
| Что такое Wide-64 | Сборка с `STRATA_WINDOW_MAX_T=64`: окно до 64 строк (1 принятый + ≤63 драфта), все 48 слоёв одним CUDA-графом на каждую ширину; `kVerifyLongT = kVerifyMaxT` |
| Как доказывают bit-exact | 3 уровня: `memcmp` float-буферов на ядро (T=1..8 в `main`, +17..64 в PR), `memcmp` против раздельных вызовов и против 3 реплеев графа, и token-id паритет (512/512, 14/14, 400/400 токенов) |
| За счёт чего | T — только внешняя размерность: порядок `fmaf` и бабочка `xor` сохранены, раскладка варпов подобрана под уровни редукции, точная инстанциация по T, детерминированный план без атомиков |
| Где дрейф допущен | MoE W64 TC `rel_rms ≤ 2e-3` (побайтово только pure-cold), QSA 3-out при `n_out < 4096` и T=48/64 `max_abs ≤ 1e-4` |
| Политика окна | Не AIMD: `DraftPolicy` сравнивает E/стоимость для MTP vs lookup по EMA измеренных времён; `--spec-min-p`, `--draft-conf`, `--lookup-sizes`, `--draft-cap`; `set_fixed_costs`/`--deterministic` замораживает таблицу |
| Графы | `exec_[2][kVerifyLongT+1]` + `exec_nr_[2][...]` + commit-граф + LRU-банк батчевых раскладок; захват ленивый на первый T, `--lookup-max-t`/`capture_all` — заранее; OOM → эвикция графов других ширин, «largest first» |
| Стоимость | 32K T=64: 22.011 мс/окно (сумма по потокам) / 15.69 мс/раунд до PR; 18.333 → 11.730 мс/окно standalone; 10.866 с #8684; 10.047 в тройном стеке. W16 не ускоряется (+0.4 %) |
| Откат состояния | Реализован, но не ReplaySSM: состояние read-only в verify, commit реплеит принятый префикс из сохранённых входов; KV дописывается на все T, хвост ключей индексёра — из снапшота; коммит ~0.21 мс на 32K T=64 |
| ReplaySSM | **Не реализован** — лежит в «Consolidated Unstarted Queue»; есть лишь экспериментальный `GdnDeferredHead` (rank-one, меняет округление FP32, «exactly one row per group») |
| 128 | Не реализовано; только пункт roadmap и `kReplayWideT = 16` для коммита |
| Главное для нас | Их «bit-exact» — про токены, не про логиты; ширина окна официально признана источником near-tie флипов («a different window is a different batch»); их же guardrail запрещает судить по одному промпту, потому что два неизменённых билда разошлись на near-tie argmax |

