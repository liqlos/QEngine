# REF: seppia PR #75 — zero-VRAM wide suffix verify (AIMD, T = 16..128)

**Источник.** https://github.com/sfumato-ai/seppia/pull/75 — `feat(qwen4): zero-VRAM wide suffix verify with AIMD window (T=16..128)`,
автор `FrancescoSaverioZuppichini`. По API: `"state": "closed"`, `"merged": true`, `merged_at 2026-12-08T00:03:30Z`,
`merge_commit_sha 3af020a0da9a2bea5304a0fc37deb93ad785fae3`, head `feat/wide-suffix-verify` = `5c07de7d753f15e01a3a8ce566adebab02c71c5e`.
Объём: `"commits": 2, "additions": 665, "deletions": 125, "changed_files": 11`.

Что прочитано и откуда цитаты:

- тело PR — `api.github.com/repos/sfumato-ai/seppia/pulls/75`, поле `body`;
- полный диф — `patch-diff.githubusercontent.com/raw/sfumato-ai/seppia/pull/75.diff` (60 099 байт, unified diff, текст);
- обсуждение — `pulls/75/comments` = `[]`, `pulls/75/reviews` = `[]`; встроенных замечаний ревью нет, единственный текст —
  issue-комментарий [`#issuecomment-7500270944`](https://github.com/sfumato-ai/seppia/pull/75#issuecomment-7500270944) с замерами;
- состояние «до» для контекста (`k_max_decode_m`, `is_strong()`, размеры арен) — тарбол коммита `a8e27c5b0a7c58c3162c51443da8fc7c818241d0` (`base.sha`).

Терминология. В seppia `m` — число строк одного verify-forward, `k_draft = m - 1` — число черновиков (`const int m = static_cast<int>(batch_tokens.size()); const int k_draft = m - 1;`).
`T` в заголовке PR — ширина окна AIMD в черновиках. Ниже `T` = черновики, `m = T + 1` = строки; `k_max_decode_m = 8` (`src/models/qwen4/arch.h:54`).

Маркировка: **[инференс]** — вывод из кода, которого нет в тексте PR буквально. Всё остальное — цитата или хунк диффа.

---

## Что делает PR

### Три независимых механизма

1. **Широкий suffix-lookup + AIMD** — `src/models/common/suffix.{h,cpp}`, `src/models/common/spec_helpers.h`, `include/seppia/draft.h`.
2. **Широкая верификация в рантайме Qwen4** с чекпоинтом состояния и реплеем принятого префикса — `src/models/qwen4/{qwen4_spec,qwen4_forward,qwen4,qwen4_internal}.cpp/.h`.
3. **Защита CUDA-графов MTP-драфтера** при `accepted > 8` — `src/models/qwen4/mtp.cpp`.

Формулировка автора (тело PR, раздел Architecture) — текст дословно, вложенные подпункты развёрнуты в строки:

> - **Wide suffix lookup + AIMD (`src/models/common/suffix.{h,cpp}`):** Unified zero-allocation `lookup_wide` up to
>   `k_suffix_wide_max_tokens = 127` across Tier 1 history and Tier 2 corpus, plus `SuffixAimd` (`16 → 32 → 64 → 127` on high accept,
>   halves down to `8` on misses, respects explicit `--spec-tokens` caps).
> - **Zero extra VRAM / pinned RAM (`src/models/qwen4/{qwen4_forward,qwen4_spec}.cpp`):**
>   - Reuses existing `snap_arena` region before `dev_rollback_regions` via unified `wide_ckpt_regions()` to checkpoint exact FP32 `gdn_arena`,
>     `ple_state_arena`, `qsa_tail_arena`, and SEAL `kv_fixed_arena` (enforced by compile-time `static_assert(k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens)`).
>   - Runs wide forward via existing prefill path with exact `rope_pos_delta`, slicing `LmHead` + `LogitModifier` + `TokenConstraint` + `argmax`
>     in `<= 8`-row chunks over existing `dev_logits` with early exit on first mismatch.
>   - Skips rollback/replay entirely on 100% accept; on partial accept restores checkpoint and replays only accepted prefix
>     (`run_decode_impl` if `<= 8`, `run_wide_layers(need_final_h=false)` if `> 8`).
> - **Drafter safety (`src/models/qwen4/mtp.cpp`):** Chunked `run_kv_pairs` commit when `accepted > 8` and stable-buffer guard preventing `draft_graphs_` eviction.

### Zero extra VRAM: что именно не выделяется

Диф **не добавляет ни одной новой арены, кучи или `cudaMalloc`**. Единственные `alloc` в добавленных строках — из `nn::Ctx` поверх уже
существующих `prefill_scratch` / `decode_scratch`:

```cpp
// qwen4_forward.cpp, run_wide_layers()
+    auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
+    auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
+    auto taps = record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
// ...
+            auto tok_dev = c.alloc<int32_t>(n, 1);
```

Единственная новая host-pinned память — два слота по 128 `int32` внутри уже существующего pinned-блока (смещение 512 из 4096):

```cpp
// qwen4.cpp, allocate_state()
+        constexpr std::size_t k_wide_slot_bytes =
+            static_cast<std::size_t>(draft::k_suffix_wide_max_tokens + 1) * sizeof(int32_t);
+        static_assert(512 + 2 * k_wide_slot_bytes <= 4096);
         state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
+        state_->host_wide_tokens_pinned[0] = reinterpret_cast<int32_t*>(p + 512);
+        state_->host_wide_tokens_pinned[1] = reinterpret_cast<int32_t*>(p + 512 + k_wide_slot_bytes);
```

Это 2 x 128 x 4 = 1 КиБ pinned на весь рантайм. Device-память: чекпоинт кладётся в уже существующую `snap_arena` (см. § «Чекпоинты и откат»),
forward — в `prefill_scratch`, логиты — в `dev_logits`. `dev_logits` в `fixed_io_arena` уже размером `k_max_decode_m * model_.vocab_size * 4`
(8 строк), поэтому head нарезается ровно по 8 строк и попадает в существующий буфер без роста.

### Разделение путей: где включается wide

Новый виртуальный хук с дефолтом «ничего не делать» — то есть для любого драфтера, который его не переопределил, поведение прежнее:

```cpp
// include/seppia/draft.h
+    virtual int wide_draft_tokens(std::span<int32_t>, float) const noexcept { return 0; }
+    virtual void on_wide_round(int, int) noexcept {}
```

Гейт на раунд (все четыре условия сразу):

```cpp
// qwen4_spec.cpp, run_spec_decode()
+    const int wide_chunk_cap = prefill_chunk_cap();
+    const bool can_wide_verify = (sampler.params.temperature <= 0.0f) && !modifier.has_penalties() &&
+                                 (wide_ckpt_bytes() <= state_->snap_scratch_bytes) &&
+                                 (wide_chunk_cap > k_max_decode_m);
```

и порог по числу черновиков — wide включается ровно там, где узкий путь кончается (`k_max_decode_m - 1 = 7` черновиков максимум):

```cpp
+        const bool is_wide = wide_k >= k_max_decode_m;
```

То есть раунд либо целиком узкий (m <= 8), либо целиком широкий (m >= 9); смешанных раундов нет, и ни один раунд не теряет ширину при переключении.

### Замеры (единственный источник — комментарий, не тело PR)

В теле PR замеров нет: «Live GPU 0-diff parity + code-edit prompt benchmarks pending GPU availability — RTX 4090 currently busy with `tela`» (курсив в оригинале).
Комментарий `#issuecomment-7500270944` (2026-12-08, «RTX 4090 Zero-Contention Benchmarks», `Qwen4-35B-A3B UD-IQ4_XS`, `temperature 0.0`) даёт:

| Конфигурация | Baseline `5ff8570` | main после #75 | Δ |
|---|---:|---:|---:|
| Plain decode (`spec=none`, `kv=int8`, 262K) | 244.4 tok/s | **244.9 tok/s** | +0.20% |
| DFlash2 (`kv=seal2`, 512K) | 545.3 tok/s | **545.8 tok/s** | +0.09% |

| Нагрузка | KV | Plain | Narrow Hybrid (m <= 8) | Wide Hybrid (T <= 128) | Wide pure Suffix | Parity |
|---|---|---:|---:|---:|---:|---|
| правка файла 220 строк (1 536 tok) | `int8` | 231.0 | 1 092.3 | **2 485.9** (10.8x, 66.7 tok/rd) | 2 361.6 | 0-diff 1 536/1 536 |
| то же | `seal2` 512K | 219.6 | — | **2 434.2** (11.1x, 66.7 tok/rd) | — | 0-diff 1 536/1 536 |
| правка функции ~100 строк (600 tok) | `int8` | 242.7 | 1 133.4 | 2 628.4 | **2 633.4** (10.9x) | 0-diff 600/600 |
| обновление JSON, 20 записей (600 tok) | `int8` | 242.3 | 1 125.9 | 1 327.9 | **1 615.8** (6.7x) | 0-diff 600/600 |
| свежий не-копирующий C++20 (512 tok) | `int8` | 245.4 | 483.3 | **476.0** | 251.9 (+2.6%) | BF16 GEMM tie-break (как у narrow) |

Читать это надо так:

- на копирующих правках wide даёт 10.8–11.1x против plain и 2.3x против narrow hybrid (1 092 -> 2 486 tok/s);
- средняя длина принятия **66.7 tok/rd** при T <= 128: **[инференс]** окно почти всегда шире фактически принятого, полное принятие 127 — редкость, иначе средняя была бы ближе к пределу; то есть AIMD большую часть времени работает в верхней половине и периодически сжимается;
- на **не**-копирующем тексте wide hybrid **медленнее** narrow (476.0 против 483.3 tok/s), а pure wide suffix почти равен plain (251.9 против 245.4);
- регрессии на дефолтных путях нет: +0.20% / +0.09%.

Сборочные проверки из тела PR: `build/sm89` (`-Werror`, `CUDA_VISIBLE_DEVICES=""`) — `150/150 targets PASS`, `0` warnings; `ctest -L cpu` — `34/34 PASS`;
`scripts/perf_lint.py --strict` — `0 violations`.

### Что в общем пути всё-таки изменилось (важно для чтения «100% untouched»)

Утверждение «`m <= 8` normal decoding 100% untouched» — про семантику дефолтного пути, а не про байт-идентичность кода. Диф правит три общих места:

1. `batch_tokens` / `committed` выросли с `k_max_decode_m` до `draft::k_suffix_wide_max_tokens + 1` (128) — арифметика узкой ветки та же,
   но `committed[i]` теперь берётся из `batch_tokens[i + 1]` вместо `state_->host_draft_tokens_pinned[i]` (эквивалентно, т.к. туда же скопировано).
2. `run_qsa_layer()` теперь прибавляет `rope_pos_delta` к `pos0` — это нужно широкому проходу, который вызывает слой напрямую, минуя `set_inputs()`:

   ```cpp
   // qwen4_forward.cpp, run_qsa_layer()
   +        const int64_t rope_pos0 = static_cast<int64_t>(pos0) + state_->rope_pos_delta;
                kernels_q4::qsa_qkv_prep_bf16(
                    qg_ptr, qg_row_stride, k_src_ptr, k_src_stride, v_src_ptr, v_src_stride,
                    lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data, tokens, q_heads, kv_heads,
                    head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
   -                pos_dev ? 0 : pos0, pos_dev ? (pos_dev + 1) : nullptr, mrope_thw == nullptr, c.stream);
   +                pos_dev ? int64_t{0} : rope_pos0, pos_dev ? (pos_dev + 1) : nullptr,
   +                mrope_thw == nullptr, c.stream);
   ```

   `rope_pos_delta` ненулевой только для мультимодальных промптов (`state_->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);`
   в `prefill()` при `has_images`; для текста — `0`), поэтому для текстовых прогонов правка нулевая. **[инференс]** Для картиночных сессий это меняет
   базу RoPE в общем prefill-пути, а не только в wide.
3. Защита графов MTP (`mtp.cpp`) — см. § «AIMD-политика», пункт про графы; она влияет и на узкие раунды, т.к. меняет условие захвата.

Ниже, в §§ 2–4, все утверждения привязаны к хункам диффа.

---

## AIMD-политика

### Где живёт состояние: только host

`SuffixAimd` — обычная host-структура из одного `int`, тривиально копируемая и не полиморфная (это зафиксировано `static_assert`-ами):

```cpp
// src/models/common/suffix.h (хунк @@ -40,6 +44,38 @@)
+class SuffixAimd {
+  public:
+    constexpr void reset() noexcept { window_tokens_ = k_suffix_aimd_init_tokens; }
+    constexpr int window_tokens() const noexcept { return window_tokens_; }
+
+    constexpr void on_round(int proposed_tokens, int accepted_tokens) noexcept {
+        if (proposed_tokens < k_suffix_aimd_min_tokens) return;
+        const int64_t prop = proposed_tokens;
+        const int64_t acc = std::clamp(accepted_tokens, 0, proposed_tokens);
+        if (acc * 4 >= prop * 3) {
+            window_tokens_ = std::min(k_suffix_wide_max_tokens, window_tokens_ * 2);
+        } else if (acc * 2 < prop) {
+            window_tokens_ = std::max(k_suffix_aimd_min_tokens, window_tokens_ / 2);
+        }
+    }
+
+  private:
+    int window_tokens_ = k_suffix_aimd_init_tokens;
+};
+
+static_assert(std::is_trivially_copyable_v<SuffixAimd>);
+static_assert(!std::is_polymorphic_v<SuffixAimd>);
```

Владелец — драфтер. В `SuffixHybridMixin` (обёртка «suffix поверх MTP/DFlash2») поле добавлено рядом с кэпом:

```cpp
// src/models/common/spec_helpers.h
     Inner inner_;
     draft::SuffixIndex suffix_;
+    draft::SuffixAimd aimd_{};
     int32_t placeholder_id_ = 0;
+    int wide_max_tokens_ = draft::k_suffix_wide_max_tokens;
```

Тот же миксин даёт обе точки входа для рантайма (`include/seppia/draft.h` объявляет их виртуальными у `Drafter`):

```cpp
+    int wide_draft_tokens(std::span<int32_t> out_tokens,
+                          float temperature) const noexcept override {
+        return draft::lookup_wide_suffix(suffix_, aimd_, wide_max_tokens_, out_tokens, temperature);
+    }
+
+    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
+        aimd_.on_round(proposed_tokens, accepted_tokens);
+    }
```

Кроме миксина окно есть только у `inkling2::SuffixDrafter` (тот же паттерн: `SuffixAimd aimd_{};` + `wide_max_tokens_`). В `MtpDrafter` и `DFlash2` его нет.

**На девайсе окна нет.** В диффе `qwen4_internal.h` добавлены только `std::size_t snap_scratch_bytes`, `int32_t* host_wide_tokens_pinned[2]`, две структуры
результатов и объявления методов; ни `__device__`, ни поля в `State` под окно не появилось. Следствие: **внутри захваченного CUDA-графа окно не читается и не пишется**
(`run_wide_layers` вообще не проходит через `capture_or_replay`, см. ниже).

Сброс — на границах жизни запроса/чекпоинта, во всех трёх местах:

```cpp
     void reset(Stream stream) override {
         inner_.reset(stream);
         suffix_.reset();
+        aimd_.reset();
     }
     void restore_checkpoint(Stream stream) override {
         inner_.restore_checkpoint(stream);
         suffix_.restore_checkpoint();
+        aimd_.reset();
     }
         suffix_.reset();
         suffix_.save_checkpoint();
+        aimd_.reset();
```

То есть: новый запрос, откат к чекпоинту префикса и `adopt_checkpoint` (переиспользование посчитанного префикса) — все начинают с 16.

### Точные пороги

- рост: `acc * 4 >= prop * 3` — то есть **≥ 75 % принято**; `window_tokens_ = min(127, window * 2)`;
- сжатие: `acc * 2 < prop` — то есть **< 50 % принято**; `window_tokens_ = max(8, window / 2)`;
- между 50 % и 75 % — окно стоит (гистерезис);
- раунд с `proposed_tokens < 8` (в частности, любой узкий раунд) окно не двигает;
- `accepted_tokens` клампится в `[0, proposed_tokens]`, так что мусорные значения не ломают формулу;
- нижняя граница 8, верхняя 127;
- `on_round` вызывается один раз на широкий раунд, уже после forward: `drafter.on_wide_round(k_draft, out.accepted);` в `verify_wide_round`, где `k_draft = m - 1` — предложено, `out.accepted` — принято (бонусный `next_tok` в счётчик не входит).

### Реальная лестница состояний

Заявленное в PR «`16 → 32 → 64 → 127` … halves down to `8`» — упрощение. Рост — это `window * 2`, сжатие — `window / 2` (целочисленно),
поэтому после сжатия в окне появляются нечётные значения, и дальнейший рост даёт не степени двойки. Это видно в тесте (`tests/cpu/draft_suffix.cpp`).
В блоке ниже строки кода — из теста, а `//`-комментарии справа — мои пояснения, в диффе их нет:

```cpp
+    draft::SuffixAimd aimd;
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);
+    aimd.on_round(7, 7);                 // предложено < 8 -> не двигает
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);
+    aimd.on_round(16, 12);               // 12/16 = 75% -> рост
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 32);
+    aimd.on_round(32, 32);
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 64);
+    aimd.on_round(64, 50);               // 50/64 = 78% -> рост
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);
+    aimd.on_round(127, 127);
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);
+    aimd.on_round(100, 60);              // 60/100 = 60% -> стоит (между 50 и 75)
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);
+    aimd.on_round(127, 40);              // 40/127 = 31% -> сжатие
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 63);
+    aimd.on_round(63, 10);
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 31);
+    aimd.on_round(31, 0);
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 15);
+    aimd.on_round(15, 0);
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);
+    aimd.on_round(16, -5);               // clamp в 0 -> сжатие
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);
+    aimd.on_round(16, 100);              // clamp в 16 (100%) -> рост
+    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);
```

Фактически достижимое множество — не `{16,32,64,127}`, а `{8, 15, 16, 30, 31, 32, 60, 62, 63, 64, 120, 124, 126, 127}`:
[инференс] после `127 -> 63` следующий рост даст `min(127, 126) = 126`, и только следующий — 127; после `31` рост даёт 62, потом 124, потом 127.
Тестом эти переходы не покрыты (в тесте после сжатия идёт только сжатие), но они — прямое следствие `window_tokens_ * 2`.

### Взаимодействие с ограничениями `--draft-tokens`

```cpp
// src/models/common/suffix.h
+constexpr int wide_max_tokens(bool max_tokens_explicit, int max_tokens) noexcept {
+    if (!max_tokens_explicit) return k_suffix_wide_max_tokens;
+    return std::min(max_tokens, k_suffix_wide_max_tokens);
+}
```

В этой ревизии явный флаг называется `--draft-tokens` (`src/cli/args.cpp`: `if (ap.given("--draft-tokens")) { opt.drafter.max_tokens = f.draft_tokens;
opt.drafter.max_tokens_explicit = true; }`), а не `--spec-tokens`, как в тексте PR — это одно и то же поле `draft::Settings::max_tokens` / `max_tokens_explicit`.

Цепочка капов на раунд:

```cpp
+inline int lookup_wide_suffix(const SuffixIndex& suffix, const SuffixAimd& aimd, int max_tokens,
+                              std::span<int32_t> out_tokens, float temperature) noexcept {
+    if (temperature > 0.0f || max_tokens < k_suffix_aimd_min_tokens) return 0;
+    const int limit = std::min(max_tokens, aimd.window_tokens());
+    const int cap = static_cast<int>(
+        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(limit)));
+    if (cap < k_suffix_aimd_min_tokens) return 0;
+    const SuffixWideMatch m = suffix.lookup_wide(out_tokens.first(static_cast<std::size_t>(cap)));
+    if (!m.is_strong() || m.count < k_suffix_aimd_min_tokens) return 0;
+    return m.count;
+}
```

и в самом раунде ещё четыре предела:

```cpp
+            const int wide_cap = std::min({draft::k_suffix_wide_max_tokens, wide_chunk_cap - 1,
+                                           rem_ctx - 1, rem_gen - 1});
+            if (wide_cap >= k_max_decode_m) {
+                wide_k = drafter.wide_draft_tokens(
+                    std::span<int32_t>(batch_tokens.data() + 1, static_cast<std::size_t>(wide_cap)),
+                    sampler.params.temperature);
```

Практические следствия (проверяются тестом `lookup_wide_suffix`):

- `--draft-tokens 7`, заданный **явно**, полностью выключает широкий путь: `max_tokens < 8 -> 0`, тест `SEPPIA_TEST_EQ(draft::lookup_wide_suffix(idx, aimd, 7, out, 0.0f), 0);`; при этом дефолт без флага — это `max_tokens_explicit = false`, то есть кэп 127, а не 7;
- `--draft-tokens 24` даёт потолок 24, при этом окно AIMD может сидеть на 127: `SEPPIA_TEST_EQ(draft::lookup_wide_suffix(idx, aimd, 24, out, 0.0f), 24);`;
- если явного флага нет, `wide_max_tokens_ = 127`, и реальный T режется окном: `... (idx, aimd, k_suffix_wide_max_tokens, out, 0.0f) == 64`, потому что в фикстуре длина совпадения даёт максимум 64 продолжения;
- `temperature > 0` выключает широкий путь на уровне лукапа (`if (temperature > 0.0f ...) return 0;`), даже если бы гейт `can_wide_verify` пропустил раунд.

### Взаимодействие с `prefill_chunk_cap()` и PLE

`wide_chunk_cap = prefill_chunk_cap()` — это `min(cfg.profile.prefill_chunk_tokens, 2048)`, дополнительно урезанный `ple_max_stage_tokens` (`src/models/qwen4/qwen4_forward.cpp`).
Поэтому широкий раунд дополнительно ограничен профилем prefill и стейджингом PLE, а не только константой 127. Если `prefill_chunk_cap() <= 8`, гейт `wide_chunk_cap > k_max_decode_m` не пускает wide вообще.

### Что происходит внутри захваченного CUDA-графа

Для AIMD — ничего: окно host-side, широкий проход графом не является. Но широкие раунды ломают предпосылки графов **MTP-драфтера**, и это закрыто тремя правками.

1. `advance()` — захват только при стабильном taps-буфере:

```cpp
-    if (!rt_.weights_->embed_on_host && graphs_enabled_ && accepted <= k_max_decode_m) {
+    if (!rt_.weights_->embed_on_host && graphs_enabled_ && accepted <= k_max_decode_m &&
+        hc_rows == rt_.state_->dev_hc_mid) {
```

2. `run_d1_step()` — коммит KV парами (чанками) и отказ от графа, когда число принятых строк больше 8:

```cpp
+    const bool split_kv = accepted > k_max_decode_m || rt_.weights_->embed_on_host;
+    if (split_kv && accepted > 0) {
+        run_kv_pairs(kv_tokens, kv_hc_rows, kv_cell0, stream);
+    }
+    const std::span<const int32_t> staged_kv = split_kv ? std::span<const int32_t>{} : kv_tokens;
+    const int staged_acc = static_cast<int>(staged_kv.size());
```

   и ключ графа теперь строится по фактически застейдженному числу строк, а не по `accepted`:

```cpp
+    const bool stable_taps = (taps_key == nullptr || taps_key == rt_.state_->dev_hc_mid);
+    if (!rt_.weights_->embed_on_host && graphs_enabled_ && !split_kv && stable_taps) {
+        const MtpGraphKey key{mode, staged_acc, 1, draft_vocab, taps_key, stochastic};
         replay_or_emit(draft_graphs_, key, s, emit_body);
     } else if (!rt_.weights_->embed_on_host) {
         emit_body();
     } else {
-        if (accepted > 0) run_kv_pairs(kv_tokens, kv_hc_rows, kv_cell0, stream);
         stage_single_host_embed(anchor_token, stream);
```

3. `commit_verified_kv()` — расширенный список допустимых taps-буферов:

```cpp
-    if (!rt_.weights_->embed_on_host && graphs_enabled_ && n <= k_max_decode_m) {
+    if (!rt_.weights_->embed_on_host && graphs_enabled_ && n <= k_max_decode_m &&
+        (hc_rows == rt_.state_->dev_hc_mid || hc_rows == dev_pending_hc_)) {
```

Почему это обязательно, видно из широкого прохода: он возвращает указатель на taps, который живёт в scratch-памяти prefill,

```cpp
+    const uint16_t* const tap_ptr =
+        record_taps
+            ? taps.data
+            : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
+    return WidePassOut{need_final_h ? final_h : nn::Tensor<__nv_bfloat16>{}, tap_ptr};
```

и этот указатель уезжает в драфтер: `prop = drafter.advance(..., round_taps_ptr, ...)` и `drafter.finish_round(..., round_taps_ptr, ...)`.
**[инференс]** Граф, захваченный с ключом по транзиентному указателю, при следующем реплее прочитал бы мусор, а каждый широкий раунд порождал бы
новый ключ (указатель + `accepted` до 127) — то есть «stable-buffer guard preventing `draft_graphs_` eviction» про то, чтобы не плодить ключи на
переиспользуемую память и не вытеснить горячие узкие графы; сам кэш ограничен (`GraphCache<Key, Payload, MaxEntries>` в `src/models/common/graph.h`).

### Мелкие, но важные свойства окна

- окно **не** привязано к фактической длине совпадения: `prop = k_draft` может быть меньше окна (лукап вернул меньше токенов), и полное принятие всё равно удваивает окно;
- узкие раунды окно не сбрасывают, а только не двигают (guard по `proposed_tokens < 8`);
- окно общее на драфтер, а не на слот/сессию: в seppia один рантайм на модель, поэтому батчинг не рассматривается. **[инференс]** При нескольких слотах такое окно смешивало бы статистику разных запросов.

---

## Широкая проверка и строки

### Константы: ширина продолжения выросла, длина матча — нет

```cpp
// src/models/common/suffix.h (хунк @@ -2,16 +2,21 @@)
 inline constexpr int k_suffix_max_tokens = 7;
+inline constexpr int k_suffix_wide_max_tokens = 127;
+inline constexpr int k_suffix_aimd_min_tokens = 8;
+inline constexpr int k_suffix_aimd_init_tokens = 16;
 inline constexpr int k_suffix_max_match = 64;
```

`k_suffix_max_match = 64` не менялся: это предел **длины контекстного совпадения** (`match_len`), а `count` — число токенов **продолжения**.
То есть широкий путь не ищет более длинный контекст, он просто продолжает существующее совпадение на 127 токенов вместо 7.

### Tier 1 / Tier 2 и арбитраж

`lookup_wide` — единая точка: сначала Tier 1 (история сессии), затем, если загружен корпус, Tier 2 (mmap-корпус), с тем же гистерезисом в 2 токена, что и у узкого пути:

```cpp
// src/models/common/suffix.cpp (хунк @@ -366,7 +370,29 @@)
+SuffixWideMatch SuffixIndex::lookup_wide(std::span<const int32_t> context,
+                                         std::span<int32_t> out_tokens) const noexcept {
+    const int cap = static_cast<int>(
+        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(k_suffix_wide_max_tokens)));
+    if (cap <= 0) return {};
+    const std::span<int32_t> dst = out_tokens.first(static_cast<std::size_t>(cap));
+    const SuffixWideMatch m1 = lookup_tier1(context, dst);
+    if (corpus_entries_ == 0) return m1;
+    std::array<int32_t, k_suffix_wide_max_tokens> t2_buf{};
+    const SuffixWideMatch m2 =
+        lookup_tier2(context, std::span<int32_t>(t2_buf.data(), static_cast<std::size_t>(cap)));
+    if (m2.count > 0 && (m1.count == 0 || m2.match_len >= m1.match_len + 2)) {
+        std::memcpy(dst.data(), t2_buf.data(), static_cast<std::size_t>(m2.count) * sizeof(int32_t));
+        return m2;
+    }
+    return m1;
+}
```

### «Zero-allocation»: результат пишется в чужой span

Раньше `SuffixMatch` нёс `int32_t tokens[k_suffix_max_tokens]` внутри себя, и `pick_continuation` возвращал структуру по значению с фиксированным массивом на 7.
Теперь массив вынесен в наследника, а заполнение идёт в `std::span<int32_t>` вызывающего:

```cpp
// src/models/common/suffix.h
-struct SuffixMatch {
-    int32_t tokens[k_suffix_max_tokens] = {};
+struct SuffixWideMatch {
     int count = 0;
     int match_len = 0;
     bool from_corpus = false;
     ...
+struct SuffixMatch : SuffixWideMatch {
+    int32_t tokens[k_suffix_max_tokens] = {};
+};
+
+static_assert(std::is_trivially_copyable_v<SuffixWideMatch>);
+static_assert(!std::is_polymorphic_v<SuffixWideMatch>);
```

```cpp
// src/models/common/suffix.cpp (хунк @@ -25,12 +25,14 @@)
-SuffixMatch pick_continuation(const int32_t* toks, std::size_t limit_n,
-                              const std::array<std::size_t, k_max_ties>& ties, int n_ties,
-                              int best_ml, int max_tokens, bool from_corpus) noexcept {
-    SuffixMatch out{};
-    if (n_ties <= 0 || max_tokens <= 0) return out;
-    const int cap = std::min(max_tokens, k_suffix_max_tokens);
+SuffixWideMatch pick_continuation(const int32_t* toks, std::size_t limit_n,
+                                  const std::array<std::size_t, k_max_ties>& ties, int n_ties,
+                                  int best_ml, std::span<int32_t> out_tokens,
+                                  bool from_corpus) noexcept {
+    SuffixWideMatch out{};
+    const int cap = static_cast<int>(
+        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(k_suffix_wide_max_tokens)));
+    if (n_ties <= 0 || cap <= 0) return out;
```

и внутри цикла: `out_tokens[static_cast<std::size_t>(k)] = pick; out.count = k + 1;`.

Никаких выделений: Tier 2 — один `std::array<int32_t, k_suffix_wide_max_tokens>` на стеке (512 Б), результат — в переданном span,
`SuffixWideMatch` возвращается по значению (только скаляры, без массива). Узкий API не изменился — `SuffixMatch` остался прежним по раскладке полей
и `lookup()` просто делегирует в широкий с кэпом 7:

```cpp
 SuffixMatch SuffixIndex::lookup(std::span<const int32_t> context, int max_tokens) const noexcept {
-    const SuffixMatch m1 = lookup_tier1(context, max_tokens);
-    if (corpus_entries_ == 0) return m1;
-    const SuffixMatch m2 = lookup_tier2(context, max_tokens);
-    if (m2.count > 0 && (m1.count == 0 || m2.match_len >= m1.match_len + 2)) return m2;
-    return m1;
+    SuffixMatch out{};
+    const int cap = std::clamp(max_tokens, 0, k_suffix_max_tokens);
+    if (cap <= 0) return out;
+    static_cast<SuffixWideMatch&>(out) =
+        lookup_wide(context, std::span<int32_t>(out.tokens, static_cast<std::size_t>(cap)));
+    return out;
 }
```

### Как матч становится числом строк

1. `lookup_wide_suffix` возвращает `m.count` — сколько токенов продолжения записано (не больше `cap = min(wide_max_tokens_, aimd.window_tokens())`),
   и только если матч сильный и `m.count >= 8`.
2. В раунде это `wide_k`; wide включается при `wide_k >= k_max_decode_m` (>= 8), иначе раунд идёт прежним узким путём.
3. Строки: `m = k_draft + 1`; нулевая строка — якорь, дальше черновики: `batch_tokens[0] = anchor;` и `for (int i = 0; i < k_draft; ++i) batch_tokens[i + 1] = ...`.
4. Верификация: `verify_wide_round(std::span(batch_tokens.data(), k_draft + 1), round_pos, ...)`, где `const int m = static_cast<int>(batch_tokens.size()); const int k_draft = m - 1;`.
5. Фиксация: `committed[0..accepted]` — принятые черновики плюс бонусный `next_tok`; в историю пишутся `batch_tokens[0..keep_acc]`.

Соответствие `count` -> `count` строк проверено в CPU-тесте (включая отсутствие off-by-one на 128-м элементе):

```cpp
// tests/cpu/draft_suffix.cpp
+    for (const int req_len : {16, 64, 127}) {
+        std::vector<int32_t> out(static_cast<std::size_t>(req_len), -1);
+        const draft::SuffixWideMatch m = idx.lookup_wide(out);
+        SEPPIA_TEST_CHECK(m.is_strong());
+        SEPPIA_TEST_CHECK(!m.from_corpus);
+        SEPPIA_TEST_EQ(m.match_len, 8);
+        SEPPIA_TEST_EQ(m.count, req_len);
+        for (int i = 0; i < req_len; ++i) {
+            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i)], 1000 + i);
+        }
+    }
+
+    std::vector<int32_t> oversized(200, -1);
+    const draft::SuffixWideMatch clamped = idx.lookup_wide(oversized);
+    SEPPIA_TEST_EQ(clamped.count, draft::k_suffix_wide_max_tokens);
+    SEPPIA_TEST_EQ(oversized[126], 1126);
+    SEPPIA_TEST_EQ(oversized[127], -1);
```

### Как строки проверяются за один шаг

**Один forward на все m строк.** `run_wide_layers` повторяет цикл prefill (эмбеддинг -> `run_layer` по слоям с `is_prefill = true` -> `run_hc_mix` для `final_h`),
а не вызывает `prefill()`; работает он в `prefill_scratch`:

```cpp
// src/models/qwen4/qwen4_forward.cpp
+    SEPPIA_CHECK(n > 0 && n <= draft::k_suffix_wide_max_tokens + 1 && n <= prefill_chunk_cap(),
+                 "qwen4::run_wide_layers: width out of range");
+    SEPPIA_CHECK(pos0 >= 0 && pos0 + n <= state_->max_ctx,
+                 "qwen4::run_wide_layers: position exceeds max_ctx_tokens");
+    SEPPIA_CHECK(pinned_slot == 0 || pinned_slot == 1, "qwen4::run_wide_layers: invalid slot");
+
+    ensure_kv_capacity(pos0 + n);
+    ...
+    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
+                              state_->prefill_scratch.capacity_bytes(), stream_.get());
```

`run_layer(...)` вызывается с `is_prefill = true` и `pos0` (`run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid, next_layer_norm_w(...), false, pos0, nullptr, nullptr, true, false, false, record_taps ? taps.data : nullptr)`),
поэтому широкий проход использует prefill-ветку GEMM'ов и ту же KV-запись, что и обычный prefill.

**Голова режется по 8 строк с ранним выходом по первому расхождению.** Forward уже посчитан целиком — экономится только `LmHead` + `LogitModifier` + bitmask + `argmax`:

```cpp
+    for (int off = 0; off < m && !mismatch; off += k_max_decode_m) {
+        const int slice_m = std::min(k_max_decode_m, m - off);
+        nn::Ctx lm_ctx = nn::Ctx::over(state_->decode_scratch.data(),
+                                       state_->decode_scratch.capacity_bytes(), stream_.get());
+        const nn::Tensor<const __nv_bfloat16> h_slice{
+            wp.final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
+            model_.hidden};
+        lm_head.forward(lm_ctx, h_slice, {state_->dev_logits, slice_m, model_.vocab_size});
+        const float* slice_logits = modifier.apply(state_->dev_logits, state_->dev_logits, nullptr,
+                                                   slice_m, model_.vocab_size, stream_.get());
+        ...
+        sampler.argmax(lm_ctx, {slice_logits, slice_m, model_.vocab_size}, state_->dev_argmax,
+                       model_.vocab_size, hws);
+        CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
+                                   static_cast<std::size_t>(slice_m) * sizeof(int32_t),
+                                   cudaMemcpyDeviceToHost, stream_.get()));
+        cuda::sync_download(stream_.get());
```

Правило принятия — жадное сравнение argmax с черновиком; строка `r` предсказывает токен позиции `r + 1`:

```cpp
+        for (int j = 0; j < slice_m; ++j) {
+            const int r = off + j;
+            const int32_t target_tok = state_->host_draft_tokens_pinned[j];
+            if (r < k_draft) {
+                if (target_tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
+                    out.accepted = r + 1;
+                } else {
+                    out.next_tok = target_tok;
+                    mismatch = true;
+                    break;
+                }
+            } else {
+                out.next_tok = target_tok;
+            }
+        }
```

Ограничение (JSON-схема/грамматика) обрабатывается по слайсам, а его состояние откатывается в конце раунда:

```cpp
+    const int c_mark = constraint != nullptr ? constraint->checkpoint() : 0;
+        ...
+            apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
+                                model_.vocab_size, slice_draft, constraint, stream_.get());
+        ...
+    if (constraint != nullptr) constraint->rollback_to(c_mark);
+    drafter.on_wide_round(k_draft, out.accepted);
```

Возврат раунда — `WideVerifyOut{accepted, next_tok, taps_ptr}`; `taps_ptr` подставляется вместо `taps_dev` в `finish_round`/`advance`:
`-                nullptr, taps_dev, round_pos + 1, stream_.get());` -> `+                nullptr, round_taps_ptr, round_pos + 1, stream_.get());`.

### Потолки на T: почему 128, а не больше

1. 127 черновиков -> 128 строк, и `run_wide_layers` это проверяет (`n <= k_suffix_wide_max_tokens + 1`).
2. Компиляторная привязка к ширине окна запечатанного KV:

   ```cpp
   // src/models/qwen4/qwen4_forward.cpp
   +static_assert(draft::k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens);
   ```

   при `inline constexpr int k_seal_distance_tokens = 208;` (`include/seppia/kv.h`) — 128 < 208. В том же заголовке рядом: `k_max_full_visits = 128`, `k_seal_sink_tokens = 128`, `k_seal_ring_tokens = 256`, `k_seal_block_tokens = 16`.
3. Рантайм-капы раунда: `wide_cap = min({127, prefill_chunk_cap() - 1, rem_ctx - 1, rem_gen - 1})` и требование `wide_cap >= 8`.
4. Буферы: `std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> batch_tokens{}` и `committed{}` (по 512 Б на стеке), плюс `static_assert(512 + 2 * k_wide_slot_bytes <= 4096)` для pinned-слотов.

**[инференс]** 128 — это «строка в строку» с двумя пределами KV-структур: бюджетом полных визитов (`k_max_full_visits = 128`) и расстоянием запечатки (`k_seal_distance_tokens = 208`),
внутри которого строки ещё можно переписать, не задев блок запечатки. При 129 строках пришлось бы пересматривать оба инварианта; автор остановился на 128 и закрепил отношение `static_assert`-ом.
Именно поэтому константа 127, а не 127.5/128/256 — она выведена из чужого предела, а не выбрана круглой.

---

## Чекпоинты и откат

### Что именно чекпоинтится

Список регионов задан одной функцией — это и есть «единый источник правды» о том, что широкий проход может испортить:

```cpp
// src/models/qwen4/qwen4_forward.cpp (хунк @@ -85,6 +85,19 @@)
+static_assert(draft::k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens);
+
+std::array<std::pair<void*, std::size_t>, 4> wide_ckpt_regions(const State& st) noexcept {
+    return {{
+        {st.gdn_arena.data(), st.gdn_arena.capacity_bytes()},
+        {st.has_ple ? st.ple_state_arena.data() : nullptr,
+         st.has_ple ? st.ple_state_arena.capacity_bytes() : 0},
+        {st.qsa_tail_arena.data(), st.qsa_tail_arena.capacity_bytes()},
+        {kv::is_sealed(st.kv_fmt) ? st.kv_fixed_arena.data() : nullptr,
+         kv::is_sealed(st.kv_fmt) ? st.kv_fixed_arena.capacity_bytes() : 0},
+    }};
+}
```

Что в этих аренах лежит (по `allocate_state`/`allocate_scratch` в `src/models/qwen4/qwen4.cpp`):

| Арена | Содержимое | Тип |
|---|---|---|
| `gdn_arena` | состояние всех GDN-слоёв: свёртка (`gdn_conv[g]`, `c_off`) + рекуррентное (`gdn_rec[g]`, `r_off`) | **FP32** (`reinterpret_cast<float*>` для обоих) |
| `ple_state_arena` | состояние PLE-свёртки (`ple_conv`) | FP32 |
| `qsa_tail_arena` | «хвост» QSA-индексатора по полным слоям: `num_full * ratio * indexer_head_dim * sizeof(float)` | FP32 |
| `kv_fixed_arena` | только для sealed-форматов: sink-визиты и ring-окно KV (`kv_k_sink/kv_v_sink`, `kv_k_win/kv_v_win`) | по формату KV |

Ключевое отличие от узкого отката: узкий путь снимает **пер-строчные** снапшоты, и рекуррентное состояние там пишется в **fp16**:

```cpp
// qwen4.cpp, allocate_state(): arena пер-строчных снапшотов
        constexpr int k_rec_snap_slots = k_max_decode_m - 1;
        const std::size_t conv_b =
            static_cast<std::size_t>(k_max_decode_m) * conv_elems * sizeof(float);
        const std::size_t rec_b =
            static_cast<std::size_t>(k_rec_snap_slots) * rec_elems * sizeof(__half);
        ...
            push_region(state_->gdn_conv_snap[gi], state_->gdn_conv[gi], conv_elems, false);
            push_region(state_->gdn_rec_snap[gi], state_->gdn_rec[gi], rec_elems, true);
```

То есть: узкий откат — 8 fp32-слотов свёртки + 7 fp16-слотов рекуррентного состояния + 8 слотов PLE, восстановление по индексу принятой строки;
широкий чекпоинт — **одна точная fp32-копия** всей арены, восстановление целиком. В PR это названо «exact FP32 `gdn_arena`» — и это осознанный шаг в сторону точности:
fp16-снапшот на 7 слотов не может обслужить откат с 127 строк.

### Где живёт чекпоинт и почему это «zero extra VRAM»

```cpp
// src/models/qwen4/qwen4_forward.cpp
+std::size_t Qwen4Runtime::wide_ckpt_bytes() const noexcept {
+    constexpr std::size_t k_align_bytes = 256;
+    std::size_t total = 0;
+    for (const auto& [ptr, bytes] : wide_ckpt_regions(*state_)) {
+        if (bytes > 0 && ptr != nullptr) total += math::align_up(bytes, k_align_bytes);
+    }
+    return total;
+}
+
+void Qwen4Runtime::copy_wide_checkpoint(bool save) {
+    constexpr std::size_t k_align_bytes = 256;
+    SEPPIA_CHECK(wide_ckpt_bytes() <= state_->snap_scratch_bytes,
+                 "qwen4: snap_arena too small for wide checkpoint");
+    auto* base = static_cast<std::byte*>(state_->snap_arena.data());
+    std::size_t off = 0;
+    for (const auto& [live, bytes] : wide_ckpt_regions(*state_)) {
+        if (bytes == 0 || live == nullptr) continue;
+        void* const dst = save ? static_cast<void*>(base + off) : live;
+        const void* const src = save ? live : static_cast<const void*>(base + off);
+        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_.get()));
+        off += math::align_up(bytes, k_align_bytes);
+    }
+}
```

Границы области заданы одной строкой в `allocate_state`:

```cpp
// qwen4.cpp (хунк @@ -433,6 +433,7 @@)
         state_->dev_rollback_regions =
             reinterpret_cast<kernels_q4::RollbackRegion*>(state_->snap_arena.at(rb_off));
+        state_->snap_scratch_bytes = rb_off;
         state_->rollback_regions_count = static_cast<int>(regions.size());
```

`rb_off` — смещение массива `RollbackRegion` внутри `snap_arena`, то есть `snap_scratch_bytes` = весь объём снапшотной части арены. Чекпоинт пишется с `off = 0`.
**[инференс]** Значит чекпоинт **накладывается на те же байты**, где лежат узкие пер-строчные снапшоты (`cs_off`, `rs_off`, `ps_off` начинаются с нуля). Это не ошибка, потому что:

- в широком раунде `rollback_recurrent_to()` не вызывается вообще: состояние возвращает `replay_wide_accepted` (см. ниже), поэтому пер-строчные снапшоты в этом раунде не нужны;
- следующий узкий раунд заново пишет снапшоты: `run_decode_impl(m, true, true)` вызывается с `record_snapshots = true`;
- если чекпоинт не влезает, широкий путь не включается: `wide_ckpt_bytes() <= state_->snap_scratch_bytes` стоит в `can_wide_verify` (fail-closed, без падения).

Отдельно стоит заметить: в рантайме уже есть **другая** чекпоинт-арена (`state_->checkpoint_arena` с `ckpt_gdn`, `ckpt_ple`, `ckpt_qsa_tail`, `ckpt_logits`, `ckpt_k_win/v_win`),
используемая для `save_checkpoint`/`restore_checkpoint`. Широкий путь её **не** использует — иначе это была бы вторая полная копия состояния и уже не «zero extra VRAM».
Точная формулировка: «ноль новых выделений», а не «ноль копирований».

### Когда снимается и когда восстанавливается

```cpp
// src/models/qwen4/qwen4_spec.cpp, verify_wide_round()
+    const int m = static_cast<int>(batch_tokens.size());
+    const int k_draft = m - 1;
+    copy_wide_checkpoint(true);
+    const WidePassOut wp = run_wide_layers(batch_tokens, round_pos, 0, need_dflash_taps, true);
```

Снятие — **до** широкого forward, один раз на раунд. Восстановление — только при частичном принятии:

```cpp
// qwen4_spec.cpp, run_spec_decode()
         const int keep_acc = terminal ? std::max(0, emit_n - 1) : accepted;
 
         if (keep_acc < k_draft) {
-            rollback_recurrent_to(keep_acc);
+            if (is_wide) {
+                round_taps_ptr = replay_wide_accepted(
+                    std::span<const int32_t>(batch_tokens.data(),
+                                             static_cast<std::size_t>(keep_acc + 1)),
+                    round_pos, need_dflash_taps, taps_dev);
+            } else {
+                rollback_recurrent_to(keep_acc);
+            }
         }
```

То есть при **100 % принятии реплея нет вообще** (это ровно то, что в PR названо «Skips rollback/replay entirely on 100% accept»). При частичном принятии:

```cpp
+const uint16_t* Qwen4Runtime::replay_wide_accepted(std::span<const int32_t> tokens, int round_pos,
+                                                   bool need_dflash_taps,
+                                                   const uint16_t* decode_taps_dev) {
+    copy_wide_checkpoint(false);
+    const int n = static_cast<int>(tokens.size());
+    if (n <= k_max_decode_m) {
+        set_inputs(tokens, round_pos);
+        (void)run_decode_impl(n, true, false);
+        return decode_taps_dev;
+    }
+    return run_wide_layers(tokens, round_pos, 1, need_dflash_taps, false).taps_ptr;
+}
```

Две важные детали:

- восстановление состояния — `copy_wide_checkpoint(false)` (одно D2D-копирование всей арены), затем **повторный forward** только по принятому префиксу `keep_acc + 1` строк;
- если префикс `<= 8`, реплей идёт обычным `run_decode_impl(n, true, false)` (с разрешённым графом, но без записи снапшотов), иначе — `run_wide_layers` с `pinned_slot = 1`:
  второй pinned-слот нужен, чтобы H2D токенов реплея не пересеклась с ещё не завершённой H2D первого прохода (`host_wide_tokens_pinned[2]`);
- `run_wide_layers(..., need_final_h = false)` — на реплее не нужны `final_h` (логиты), только KV и taps, поэтому голова не считается.

### Что НЕ чекпоинтится

- основной paged KV: `kv_k_heaps` / `kv_v_heaps` / `kv_aux_heaps` / `qsa_pool_heaps` — их нет в `wide_ckpt_regions`;
- `token_history` (host) — дописывается уже после раунда (`state_->token_history.push_back(batch_tokens[i])` для `i <= keep_acc`);
- состояние `LogitModifier` (penalty), RNG сэмплера, `dev_logits`, `dev_argmax`, `dev_accept`;
- `TokenConstraint` — отдельно, через `constraint->checkpoint()` / `rollback_to(c_mark)`.

**[инференс]** Почему основной KV можно не чекпоинтить: он позиционно-адресуемый, реплей пишет принятый префикс в те же `pos0..pos0 + keep_acc`, а «лишние» строки за пределами `pos`
вниманием не читаются и будут перезаписаны следующим раундом. Для sealed-форматов это не так: блок квантуется по 16 токенов вместе с соседями (`k_seal_block_tokens = 16`),
частичную перезапись блока сделать нельзя — поэтому `kv_fixed_arena` (sink + ring window) входит в чекпоинт, а `static_assert(k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens)`
держит ширину раунда внутри незапечатываемого расстояния.

### Цена и свойства отката

- **1** копирование состояния на каждый широкий раунд (save) + **1** при частичном принятии (restore) + повторный forward по `keep_acc + 1` строкам;
- при полном принятии — ни restore, ни replay;
- копирование идёт по `capacity_bytes()` арен, а не по фактическим данным, и не зависит от T: цена чекпоинта постоянна и платится всегда (даже если mismatch на первой строке);
- восстановление — целиком, без частичности: «перемотать на 3 строки» нельзя, можно только «вернуть состояние и пересчитать 4 строки»;
- для сравнения, узкий откат: `rollback_recurrent_to(accepted_idx)` -> `kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions, state_->rollback_regions_count, state_->rollback_total_ctas, accepted_idx, stream_.get());`
  с проверкой `SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m - 1, "qwen4: invalid rollback snapshot index");` — то есть узкий механизм рассчитан максимум на 7 принятых и восстанавливает fp16-снапшоты по индексу, без копирования арены.

Это два разных механизма, и в одном раунде они не смешиваются: `is_wide` выбирает либо `replay_wide_accepted`, либо `rollback_recurrent_to`.

---

## Что переносимо к нам

Наши вводные (по нашим же документам, чтобы не путать): `MAXM = 64` (`src/flash/flash.h:172`), `k` шага ограничен `MAXP - 1 = 63` (`src/flash/flash_capi.cpp:6607`),
то есть `m = k + 1 <= 64`, lookup-драфты `lk_lmax_ <= 63` (`k_lk_emit` пишет `lk[1 + i]`, `i < L` — `docs/REVIEW-W64.md`, находки 1 и 4);
MoE: `NE = 256`, `TOPK = 8`, маршрутизация циклом `for (q = e; q < m*TOPK; q += NE)` (`docs/WIDE64.md` §2); GDN: «состояние уже продвигается только по принятым строкам
(отложенный commit, `k_dn_rec_bq`, `src/flash/flash_batch.cuh:199–262`), откат бесплатный» (`docs/MASTER.md:604`); бюджет строк — `lkb::cap`, слотов — `kMaxSlots = 32`.

### 1. AIMD-окно как host-счётчик на слот: T_min = 8, T_init = 16, T_max = 63

Формулу и пороги берём как есть (`acc*4 >= prop*3` — рост, `acc*2 < prop` — сжатие, между — стоять), но с нашими границами:

- `T_min = 8` — тот же нижний порог: ниже 8 черновиков широкий режим не имеет смысла ни у них (`k_suffix_aimd_min_tokens = 8`), ни у нас (у нас `m = T + 1`, при T < 8 мы просто остаёмся на текущем пути);
- `T_max = 63`, а не 127: у нас строки ограничены `MAXM = 64`, значит `T <= 63`. Рост `min(63, window*2)` даёт лестницу `8 -> 16 -> 32 -> 63`, сжатие `63 -> 31 -> 15 -> 8`; **[инференс]** достижимые состояния — `{8,15,16,30,31,32,62,63}`: та же формула, но верхняя половина срезана кэпом;
- хранить окно **по слоту** (массив на `kMaxSlots = 32`), а не одно на драфтер: у seppia один `SuffixAimd aimd_{}` в драфтере, потому что один рантайм на модель; у нас пайплайн с несколькими слотами, и общее окно смешало бы статистику разных запросов. Обновление — на host, сразу после того, как стал известен `accepted` шага (у нас это уже скачивается/считается для `k_accept_b`);
- **не** тащить окно в девайс: оно меняется раз в шаг, дешевле передать его аргументом ядра/константой шага, чем держать в `__device__` и синхронизировать. У seppia это host-поле, и это правильное решение.

### 2. Окно применяется *внутри* бюджета строк, а не вместо него

`T_eff = min(aimd[slot].window, lkb::cap(maxm, nrun, kb), 63)` — прямой аналог `const int limit = std::min(max_tokens, aimd.window_tokens());`.
Порядок важен: если окно применять снаружи бюджета, AIMD будет расти, а фактический T резать `cap`, и статистика окна разойдётся с реальностью —
у seppia этот эффект есть (`prop = k_draft` может быть меньше окна, и полное принятие всё равно удваивает окно).
Для нас это критично: при нескольких сегментах бюджет делится (`docs/WIDE64.md` §4: при `maxm = 44`, `kb = 2` выходит 20/9/4 черновика на `C = 2/4/8`), и окно 63 там недостижимо в принципе.

### 3. Гейт: широкий режим только на жадном сэмплинге и без модификаторов логитов

`(temperature == 0) && !penalties && (память влезает) && (ширина вообще возможна)` — как `can_wide_verify`. Плюс отдельный отказ внутри лукапа (`if (temperature > 0.0f ...) return 0;`),
чтобы широкий путь не включился, даже если гейт раунда когда-нибудь ослабят. У нас это же условие защищает от расхождения с неспекулятивным путём: при `temperature > 0` проверка по argmax неверна в принципе.

### 4. Не переносить чекпоинт-машину: у нас откат уже бесплатный, но именно его и надо проверить

У seppia нет отложенного commit — широкий forward пишет состояние всех строк, поэтому нужен fp32-чекпоинт и реплей. У нас GDN-состояние двигается только по принятым строкам, и откат бесплатный
(`docs/MASTER.md:604`). Значит `snap_arena`-механизм нам не нужен. **Но** перед расширением T надо закрыть ровно то, что у нас уже найдено в ревью:
`k_bmeta` пишет метаданные строк одним блоком на 32 потока (`<<<1, 32>>>`), и при `m > 32` строки 32..63 не получают `rpos/rbase/rslot/bvt` (`docs/REVIEW-W64.md`, находка 1, БЛОКЕР).
Аналог seppia-чекпоинта у нас — корректный per-row commit; если он ломается на 33-й строке, широкий T не даст ничего, кроме мусора.

### 5. Один широкий forward + чанки головы по 8 строк с ранним выходом

Структура переносится почти буквально: verify-forward одним батчем (`run_wide_layers` у них, наш `flash` шаг с `m` строками), затем голова (`LmHead` + modifier + bitmask + argmax) чанками по 8 строк
с выходом по первому расхождению. У нас голова батчится целиком (`kMaxBatchRows = 65`, `head4r.cuh`), поэтому экономия меньше, чем у них, но при `vocab` ~150k и 64 строках
ранний выход экономит 5/8 работы головы, если mismatch случился на 24-й строке. Это единственная часть широкого раунда, которую можно «недосчитать» — forward всё равно считается целиком.

### 6. Compile-time привязка T к нашим KV/индексаторным пределам

У них — `static_assert(k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens)`. У нас аналог: `static_assert(kMaxDrafts + 1 <= IDX_TAIL)` (`IDX_TAIL = 128` в `src/flash/flash.h`),
`static_assert(rows <= kMaxBatchRows)` (`65`), `static_assert(k + 1 <= kMaxStepOut)`. Смысл тот же: следующее расширение T должно падать на компиляции, а не молча ломать индексатор/ключи по позиции.

### 7. Fail-closed по памяти, а не падение

`wide_ckpt_bytes() <= state_->snap_scratch_bytes` в гейте + `SEPPIA_CHECK` внутри копирования. У нас два потолка: shared memory `k_moe_dn_g` (44 строки без dynamic smem, 64 — с ним, `docs/WIDE64.md` §3)
и бюджет `lkb::cap`. Если T не влезает — молча откатываться на достижимую ширину, а не падать; иначе один слот с большим `cap` уронит весь пайплайн.

### 8. MoE-цена ширины должна войти в политику (у seppia ответа нет)

У нас объединение экспертов растёт с `m`: `m=12->16: +21 уникальный эксперт на слой, около 1,1–1,3 мс на стадию` (`docs/MASTER.md:604`). При T = 63 это уже другой режим MoE.
Поэтому: либо поднять порог роста AIMD для экспертных моделей (например, 85 % вместо 75 %), либо ограничить `T_max` отдельно для слоёв с большим числом уникальных экспертов;
либо считать «цену широкого шага» и снижать окно при росте `uniq_experts(m)/m`. В PR этого нет — там MoE вообще не упоминается.

### 9. Что даёт выигрыш и когда его не будет

Их цифры: 10.8–11.1x против plain и 2.3x против narrow на копирующих правках (1 536 tok), и при этом **проигрыш** на свежем тексте (476.0 против 483.3 tok/s).
Практический вывод для нас: широкий режим включать не «по модели», а по факту попаданий лукапа — что AIMD и измеряет; стартовать с 16 и не поднимать выше 32, пока accept rate не стабильно выше 75 %.

### Две самые переносимые идеи

1. **AIMD-окно как host-счётчик с порогами 75 %/50 %, минимумом 8 и максимумом `min(user_cap, 63)`, применяемое внутри бюджета строк** — дешёво (один `int` на слот), детерминировано, и снимает главный вопрос «какой T ставить»: окно само находит ширину под нагрузку.
2. **«Один широкий forward, голова чанками по 8 строк с ранним выходом, при частичном принятии — откат + реплей только принятого префикса, при полном — ничего»** плюс compile-time привязка `T + 1` к пределу KV-структуры. Это шаблон, который переносится в любой движок с чекпоинтом состояния, а `static_assert` превращает «почему 127» в проверяемый инвариант.

---

## Чего в PR нет

1. **Нет AIMD на девайсе и нет per-slot/per-request окна.** Одно поле `SuffixAimd aimd_` на драфтер; батчинг и несколько слотов не рассматриваются.
2. **Нет стохастики.** Широкий путь — только жадный: сравнение `argmax` с черновиком, `sampler.verify` не вызывается, residual-распределение не сэмплируется. При `temperature > 0` широкий путь выключен на двух уровнях (гейт и лукап).
3. **Нет штрафов.** `!modifier.has_penalties()` в гейте: при включённых repetition/presence-штрафах широкий путь не работает вовсе. При этом `modifier.apply(...)` в широком раунде всё равно вызывается на каждый слайс — то есть ветка модификатора остаётся в цепочке, просто по гейту она пустая.
4. **Нет аблации AIMD.** Ни одного сравнения «фиксированный T = 127 / T = 64 / AIMD»; единственная агрегатная цифра — 66.7 tok/rd, по ней нельзя понять вклад политики.
5. **Нет цены чекпоинта.** Не сказано, сколько стоит одно D2D-копирование арены в мс и как оно масштабируется с моделью/контекстом; нет разбивки tok/s по достигнутой ширине.
6. **Нет GPU-тестов.** Расширен только `tests/cpu/draft_suffix.cpp` (lookup + AIMD). `verify_wide_round`, `replay_wide_accepted`, `wide_ckpt_regions`, откат на sealed KV — без юнит-тестов; проверка только «0-diff» на трёх промптах и `150/150 targets PASS` (сборка `build/sm89` с `CUDA_VISIBLE_DEVICES=""`).
7. **Нет анализа MoE/экспертов на ширине 128** — для MoE-модели (`Qwen4-35B-A3B`) это главный вопрос цены широкого шага, и он не затронут.
8. **Нет объяснения, почему 127, а не 128/255.** Связь с `k_max_full_visits = 128` и `k_seal_distance_tokens = 208` в тексте PR не сформулирована — только `static_assert` в коде.
9. **Нет обсуждения основного paged KV:** он не чекпоинтится, но и не объяснено, почему это безопасно (аргумент про позиционную адресацию и перезапись приходится восстанавливать из кода).
10. **Нет покрытия мультимодальности.** Широкий проход передаёт `mrope_thw = nullptr`, гейт не проверяет наличие картинок; корректность держится только на `rope_pos_delta`, теста на картиночную сессию с wide нет.
11. **Нет ревью как источника.** `pulls/75/comments` = `[]`, `pulls/75/reviews` = `[]`: дизайн не обсуждался, единственный комментарий — бенчмарки постфактум. То есть «почему так» в PR нигде не аргументировано, кроме кода.
12. **Нет реакции на латентность.** AIMD смотрит только на accept rate, не на скорость: при 100 % accept на медленной модели окно всё равно уедет в 127, даже если это медленнее.
13. **Расхождение в именовании:** в теле PR — `--spec-tokens`, в коде — `--draft-tokens` (`opt.drafter.max_tokens_explicit = true`).
14. **Нет UX для «широкий недоступен»:** при `--draft-tokens < 8` широкий путь молча выключен; ни предупреждения, ни строки в статистике.
15. **Одна модель, одна карта, `temperature 0.0`, один прогон** — переносимость чисел на другие модели/GPU не проверялась.

---

## Короткая сводка (6 строк для отчёта)

1. AIMD: host-поле `int` в драфтере; рост при `accepted*4 >= proposed*3` (>= 75 %) — `window*2`, сжатие при `accepted*2 < proposed` (< 50 %) — `window/2`, между — стоит; `proposed < 8` игнорируется; старт 16, минимум 8, максимум 127; из-за `window*2` и `window/2` реально достижимы и промежуточные 15/31/63/126, и 30/62/124.
2. Окно применяется как `limit = min(max_tokens, aimd.window_tokens())`, где `max_tokens = min(user_cap, 127)`; при явном `--draft-tokens < 8` широкий путь выключен полностью.
3. Чекпоинт: точная fp32-копия `gdn_arena` + `ple_state_arena` + `qsa_tail_arena` + (для sealed KV) `kv_fixed_arena`, в уже существующую `snap_arena` (граница — `snap_scratch_bytes = rb_off`), D2D, до forward; restore+replay только при частичном принятии, при 100 % accept — ничего.
4. Основной paged KV, `token_history`, RNG и логиты не чекпоинтятся; constraint откатывается отдельно (`checkpoint()/rollback_to`).
5. Переносимо: AIMD-окно на слот с T_max = 63 внутри `lkb::cap`, и структура «один широкий forward + голова чанками по 8 с ранним выходом + реплей только принятого префикса» с compile-time привязкой `T + 1` к пределу KV-структуры.
6. Не переносимо/не проверено: fp32-чекпоинт нам не нужен (у нас deferred commit), но у нас не закрыт per-row commit для строк 32..63 (`k_bmeta`), и в PR нет ни стохастики, ни штрафов, ни аблации AIMD, ни MoE-анализа.
