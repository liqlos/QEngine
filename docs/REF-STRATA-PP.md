# REF: Strata — блочный драфтер (DFlash2) на pipeline-параллельном сплите

Дата: 2026-12-13. Вопрос: как в Strata устроен запуск block-drafter'а (DFlash2) поверх `--layer-split` /
`--pipeline-windows`, где он живёт, как до него доходят target hidden states («tap-строки») и какое
пошаговое host-состояние при этом существует. Сравнение — с нашей схемой (драфтер целиком на последней
PP-стадии, шаг драфтера eager после графа, taps собираются локально).

Все цитаты — английский код/докстринги, номера строк — по дереву `main` на 2026-12-13.

## 0. Что именно прочитано и где что лежит

| Источник | Что даёт |
| --- | --- |
| PR #8211 (`api.github.com/repos/Niko1221/Strata/pulls/8211` + `.diff`, 2.7 МБ) | консолидирующая ветка `unified-sm120-qwen4-35b` на базу `main@209be8e61`: 106 линейных коммитов, 163 файла, +32 269 / −4 838, `state: closed`, `merged: false`, создан 2026-12-05, последнее обновление 2026-12-08 |
| `raw.githubusercontent.com/Niko1221/Strata/main/...` + tarball `main` (189 МБ исходников) | собственно механизм сплита: `engine/src/comm/split_dflash2.hpp`, `core/tap_plan.hpp`, `core/verify.{hpp,cpp}`, `core/dflash2.*`, `core/mtp.*`, `program/generate.cpp`, `prefill/prefill.cpp`, `docs/MULTI_GPU.md`, `terminal/data/settings-register.json` |
| комментарии PR (issues/comments, pulls/comments) | 30 комментариев; про сплит-драфтер — **ни одного** (только валидация по железу) |

Важная оговорка о провенансе: в диффе PR #8211 **нет** ни `split_dflash2.hpp`, ни `STRATA_PIPELINE*`,
ни `STRATA_MTP_STAGE0`. Поиск по 2.7 МБ диффа даёт только `df2_tap` ×6, `pipeline-windows` ×5,
`pipeline_windows` ×3, `layer-split` ×2 — это гейты и правки tap-захвата, а не транспорт между стадиями.
Транспорт tap-строк между стадиями появился в `main` отдельно: `settings-register.json` для
`STRATA_SPLIT_DFLASH2` даёт `"first_commit": "44b6373362"`, `"first_date": "2026-12-08"`,
`"status": "opt-in"`, `"note": "[int-oneeng-fix] architecture-branch switch (0.2.30 arch): off by default
(split DFlash2 stage taps)"`. То есть PR #8211 — это Qwen4/block-input taps, «flush layer-split prompt taps»
и очистка deferred-span; сам pipeline-транспорт — уже post-freeze работа в `main`.

Практический вывод для нас: читать надо `main`, а PR Useful как история двух конкретных фиксов
(`3d2ceaa52` — «flush layer-split prompt taps across stages», `7382acda8` — deferred tap span).

## 1. Где живёт драфтер

### 1.1 Последняя стадия (head card), целиком

`engine/src/program/generate.cpp:7335-7342`:

```cpp
// DFlash2 on a layer split: its card is the LAST stage's by default (the head rows, the embedding path and the Main role are there; only the
// earlier stages' taps cross, a few KB a window), or the FIRST stage's with STRATA_DF2_STAGE=first (a measurement seam, not a default).
const bool df2_first = [&] {
    if (!multi_gpu || stages.empty() || o.draft != "dflash2" || o.draft_auto) return false;
    if (strata::comm::split_dflash2::enabled()) return false;   // STRATA_SPLIT_DFLASH2: always run DFlash2 on final (head) stage
    const char* e = std::getenv("STRATA_DF2_STAGE");
    return e != nullptr && std::string(e) == "first";
}();
```

То же в пользовательской документации — роль карты:

> `docs/MULTI_GPU.md:49` — «**Main** | Runs the last stage of the split: the output head, the draft layer and the check of its guesses. A prompt chunk waits on it.»
> `docs/MULTI_GPU.md:109` — «The last card: also the output head and the draft layer (about 0.8 GB).»

Шапка планировщика (`engine/src/comm/split_dflash2.hpp:1-10`) формулирует контракт целиком:

```cpp
// src/comm/split_dflash2.hpp - pipeline layer-split DFlash2 tap forwarding planner (STRATA_SPLIT_DFLASH2, off by default).
//
// In --layer-split mode, DFlash2 (~539 MB packed / ~405 MB Q4_0, taps [19, 23, 27, 31, 35] on Qwen4-35B-A3B) runs on the
// final pipeline stage GPU (the head card). Any tap activations produced on earlier stage(s) (8 KiB/row/tap at n_embd=2048
// FP32, i.e. 32 KiB per tap across a 4-row window) are forwarded asynchronously into the head card's DFlash2 landing buffer
// right when the earlier stage completes its boundary handoff, overlapping the copy with the later stage(s)' compute rather
// than waiting until the final stage finishes.
```

### 1.2 Драфтер никогда не шардится

Разбиения весов драфтера между стадиями нет. То, что может «переехать» на другую карту, — только строки
draft-head'а, и это одноразовая копия при загрузке (`engine/include/strata/core/dflash2.hpp:52-55`):

```cpp
/// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
/// `head_device` >= 0 and not this card's: the head sits on another card (a layer split's last stage); the draft vocabulary's rows are gathered there and
/// copied over once, so the drafter can sit on the first stage's card.
bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device = -1);
```

Пошаговый перенос — только tap-строки (и, для MTP-варианта, source-строки residual'ов, см. §4).
Для `--batch` есть клоны на слот (`clone_alloc`/`clone_bind`, `dflash2.hpp:67-70`) — это не шардинг: у клона
свой ring/streams/graphs, но общий неизменяемый pack и draft head на той же карте.

Цена размещения — сообщение о старте (`generate.cpp:14780-14781`):

```text
It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring 0.25 GiB, a draft head 0.2 GiB, 0.1 GiB of prompt staging)
```

### 1.3 Переключатели размещения

| Ключ | Значение | Где |
| --- | --- | --- |
| `--draft dflash2 --draft-model PACK` | включает DFlash2 (по умолчанию `--draft mtp`); `--draft auto` — оба драфтера, но `df2_first` для auto выключен | `generate.cpp:4368-4370`, `7337` |
| `STRATA_DF2_STAGE=first` | «measurement seam, not a default»: драфтер на первой стадии | `generate.cpp:7340-7341` |
| `STRATA_SPLIT_DFLASH2=1` | разрешает eager-форвардинг tap'ов и **принудительно** оставляет драфтер на head-стадии | `split_dflash2.hpp:21-27`, `generate.cpp:7339`, `14791` |
| `--draft-tap output\|block-input` | какой тензор слоя читает pack (`core/tap_plan.hpp`); у Qwen4 — `block-input` | `tap_plan.hpp:4-22` |

### 1.4 DFlash2 и `--pipeline-windows` взаимно исключены

Это ключевая точка дизайна. `generate.cpp:7162-7166`:

```cpp
if (on && o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp")
    std::fprintf(stderr, "strata generate: --pipeline-windows is off by default here: DFlash2 drafts from the finished window's taps on "
                         "every stage (--draft mtp keeps the pipeline)\n");
on = on && !o.mtp.empty() && o.spec >= 2 && !batch_blocks_pw && o.peer_device < 0 && !helpers_a && !o.adapt_async &&
     !(o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp");
```

`generate.cpp:7180-7182` (причина):

```cpp
: o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp"
      ? "DFlash2 drafts from the finished window's taps on every stage, so the next window's drafts cannot exist while this one still runs (the speculative window the MTP's chain makes has no DFlash2 counterpart; see RESULTS-DF2MGPU.md)"
```

В версии PR формулировка короче (`s8211.diff:31097`):

```text
"it does not run beside --pipeline-windows (the MTP's speculative next window has no DFlash2 counterpart); --pipeline-windows 0"
```

Смысл: MTP-драфтер — это рекуррентная цепочка из одного residual'а (её можно запустить «вперёд», на догадке),
а DFlash2-блок читает taps **завершённого** окна со всех стадий, поэтому спекулятивного следующего окна для
него не существует. Отсюда два разных дизайна в одном движке: (а) DFlash2 на head-стадии без пайплайна,
(б) MTP-цепочка с пайплайном и драфтером на стадии 0 (§4).

Оговорка: условие срабатывает только когда DFlash2 — **единственный** драфтер (`!o.draft_auto &&
o.draft_fallback != "mtp"`). С `--draft-fallback mtp` (или `--draft auto`) пайплайн остаётся включённым, но
черновики в нём даёт MTP-слой, а DFlash2 работает вне пайплайна.

## 2. Как ходят tap-строки

### 2.1 Два независимых пути и общий контракт

| | prefill («prompt taps») | decode («window taps») |
| --- | --- | --- |
| Кто пишет | каждая стадия в свой `Prefill::tap_dev_` | каждая стадия в свой `Verifier::tap_dev_` |
| Куда | landing `[2048][n_taps][n_embd]` на карте драфтера | landing `[rows][n_taps][n_embd]` на карте драфтера (`df2.landing()`) |
| Когда копия | на границе **каждого** prefill-чанка, до hand-off чанка следующей стадии | после окна: либо сразу на hand-off (eager), либо в `gather_taps` в конце |
| Синхронность | `cudaMemcpy2DAsync` + `cudaStreamSynchronize` на copy-stream (хост блокируется) | `cudaMemcpyPeerAsync` на tap-stream + событие; потребитель ждёт событие, хост не блокируется |
| Порядок | watermark: контекст драфтера обновляется только до `min(reached[k])` по стадиям | барьер окна: все стадии окна уже отдали строки |

Общий элемент — `tap_dev_` стадии (`engine/include/strata/core/verify.hpp:847`):

```cpp
float* tap_dev_ = nullptr;                    ///< [max_t][n_taps][n_embd]
float* tap_scratch_ = nullptr;                ///< one row's streams, [hc][n_embd]
cudaStream_t tap_cs_ = nullptr;               ///< gather_taps: this stage's copies of its taps (lazily created on device_)
cudaEvent_t tap_ev_ = nullptr;
cudaEvent_t tap_ready_ev_ = nullptr;          ///< STRATA_SPLIT_DFLASH2: cs_ -> tap_cs_ handoff event on overlapped chain
float* tap_fwd_landing_ = nullptr;            ///< STRATA_SPLIT_DFLASH2: head-stage DFlash2 landing (nullptr = off)
int tap_fwd_dev_ = -1;
int tap_fwd_rows_ = 0;                        ///< rows already forwarded eagerly for the current window
```

Тип данных — **FP32, без конверсии**: заголовок `verify.hpp:486-492` прямо это фиксирует.

```cpp
/// After a window (every stage's run has returned, so the taps are final): copy rows [row0, row0 + rows) of every stage's taps into
/// `landing` rows [dst_row0, ...) as [row][tap_total()][n_embd] floats, on `landing_device` (any card; cudaMemcpyPeerAsync, no P2P needed;
/// a single-stage chain is one copy).  The copies run on each stage's own tap stream, not behind its commit; `wait_stream` (the drafter's,
/// on landing_device) then waits on an event of each, so the host does not block.  Bytes are copied as they are (no conversion).
```

### 2.2 Раскладка landing-буфера и порядок слотов

Landing — плоский массив `[row][tap_total][n_embd]` float32 на карте драфтера. Драфтер выделяет его при загрузке
с запасом по строкам (`engine/src/core/dflash2.cpp:407`):

```cpp
ok = ok && dev(&landing_, (size_t) std::max<int>(kRows, strata::kernels::kVerifyLongT) * std::max<size_t>(taps_.size(), 1) * (size_t) N_);
```

где `kRows = 8` (anchor + 7 масок) и `kRing = 2064` (`dflash2.hpp:40-43`), а `kVerifyLongT` = `kVerifyMaxT`
(когда `kVerifyMaxT > kVerifyNarrowT`) либо `2 * kVerifyMaxT` (`kernels/verify_kernels.hpp:31`), т.е. на
широких сборках landing заметно больше 8 строк — под wide-commit.

Кто в какой слот пишет — решает один общий планировщик `engine/include/strata/core/tap_plan.hpp`; именно это
гарантирует, что захват, сборка и размер буфера драфтера не разойдутся:

```cpp
/// The slot in the pack's order where this stage's first kept tap goes in the gathered row ([rows][total][n_embd]).
inline int slot0(const std::vector<int>& requested, Style s, int lb, int n_layers) {
    int n = 0;
    for (int r : requested) {
        if (!requested_ok(r, n_layers)) continue;
        if (layer_of(r, s) < lb) ++n;
    }
    return n;
}
```

Порядок слотов — **порядок запросов в pack'е**, а не порядок стадий: стадия k пишет свои `nt` tap'ов,
начиная со `slot0 = число валидных запросов, чей слой ниже lb`.
`block-input` сдвигает слой на +1: `layer_of(r) = r + 1` (`tap_plan.hpp:38`), поэтому Qwen4-пакет
с `taps [19,23,27,31,35]` реально читает слои **{20,24,28,32,36}** (это же множество у нас в `WIDE64.md:163`).

Геометрия проверяется юнит-тестом (`engine/tests/comm/test_uniep_multicast_determinism.cpp:228-263`),
который заодно даёт арифметику байт:

```cpp
// Qwen4-35B-A3B: L=40, n_embd=2048, DFlash2 taps [19,23,27,31,35] block-input (layers [20,24,28,32,36])
// 2-stage split 20/20: all 5 block-input taps [20,24,28,32,36] sit on head stage 1 -> 0 forwarded
CHECK(p.forwarded_taps == 0 && p.forwarded_bytes_per_row == 0);
CHECK(p.boundary_bytes_per_row == 4 * 2048 * 4);   // 32 KiB/row
// 3-stage split 12,28: stage 1 [12,28) has [20,24] -> 2 taps forwarded (16 KiB/row ...)
```

То есть при типичном сплите 20/20 у Qwen4 **ничего не форвардится** (все tap-слои на head-стадии),
а при 12,28 — 2 tap'а = 16 КиБ/строка; при окне 8 строк это 128 КиБ на окно, вдвое меньше самого
граничного hand-off (4-stream HC residual: `boundary_bytes_per_row = 4 * n_embd * sizeof(float)` = 32 КиБ/строка).

### 2.3 Decode-путь: `gather_taps` и eager-форвардинг

Планировщик (`split_dflash2.hpp:77-81`):

```cpp
/// Whether an earlier stage verifier should eagerly enqueue its async tap copy to the head stage's landing buffer right
/// when it hands off boundary activations to the next stage (overlapping PCIe tap forwarding with the head stage's compute).
inline bool eager_forward_eligible(bool split_df2_on, int stage_dev, int landing_dev, int stage_taps, bool is_batch_rec) {
    return split_df2_on && stage_taps > 0 && stage_dev != landing_dev && !is_batch_rec;
}
```

(Замечание: в проде эта функция **не вызывается** — её тестирует только юнит-тест; те же условия продублированы
внутри `forward_stage_taps`, см. ниже. Это одна из «мёртвых ручек», см. §6.)

Реальный код (`engine/src/core/verify.cpp:991-1029`):

```cpp
void Verifier::forward_stage_taps(int rows, bool wait_cs) {
    tap_fwd_rows_ = 0;
    if (tap_fwd_landing_ == nullptr || !tap_on_ || tap_layers_.empty() || device_ == tap_fwd_dev_ || batch_rec_ || rows <= 0) return;
    ...
    const int nt_all = tap_total();
    const int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? ... , (int) lb_, (int) g_->n_layers);
    const int64_t nv = (int64_t) tap_layers_.size();
    for (int r = 0; r < rows; ++r) {
        const float* src = tap_dev_ + (size_t) r * (size_t) (nv * N);
        float* dst = tap_fwd_landing_ + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N;
        if (cudaMemcpyPeerAsync(dst, tap_fwd_dev_, src, device_, (size_t) (nv * N) * 4, tap_cs_) != cudaSuccess) { ... }
    }
    if (cudaEventRecord(tap_ev_, tap_cs_) != cudaSuccess) { ... }
    tap_fwd_rows_ = rows;
}
```

Когда именно копия ставится в очередь — два места в `Verifier::run` (`verify.cpp:5404-5410` и `5475-5480`):

```cpp
// overlapped split (STRATA_SPLIT_OVERLAP): no host sync between the stages
if (!nl.join(err)) return false;
nl.handed = true;
++windows;
if (tap_fwd_landing_ != nullptr) forward_stage_taps(T, true);   // <- сразу после hand-off дверbell'а
const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
...
// серийный сплит: окно уже синхронизировано
if (tap_fwd_landing_ != nullptr) forward_stage_taps(T, false);
if (next_ != nullptr && !next_->run(T, tokens, pos0, pool, next_user_, out, err)) return false;
```

`wait_cs = true` означает: записать `tap_ready_ev_` на вычислительном потоке стадии (`cs_`) и заставить
`tap_cs_` ждать это событие — то есть копия начинается ровно после того, как стадия досчитала окно, и идёт
параллельно работе следующих стадий. `wait_cs = false` — стадия уже синхронизирована.

Потребитель (`verify.cpp:1030-1048`):

```cpp
const bool eager_hit = v->tap_fwd_landing_ == landing && v->tap_fwd_dev_ == landing_device &&
                       row0 == 0 && dst_row0 == 0 && rows <= v->tap_fwd_rows_ && v->tap_ev_ != nullptr;
v->tap_fwd_rows_ = 0;
if (eager_hit) {
    const OnDevice on_dst(landing_device);
    if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) { ... }
    if (v->le_ >= g_->n_layers) break;
    continue;
}
```

То есть при попадании в eager-путь на head-стадии **не копируется ничего**: поток драфтера просто ждёт
событие каждой стадии. Иначе `gather_taps` сам делает `cudaMemcpyPeerAsync` для этой стадии на её `tap_cs_`
и тоже выставляет событие. `gather_taps` обходит цепочку `v = this; v = v->next_` — «собрать всё на карту
драфтера» делает первая стадия.

Вызов со стороны движка (`generate.cpp:14806-14812`):

```cpp
// the taps of the window just run (rows 0..rows-1), where the drafter reads them: the verifier's own buffer on one card; on a layer split every
// stage's share landed on the drafter's card (Verifier::gather_taps; the drafter's stream waits on the copies)
auto df2_win_taps = [&](int rows, std::string& e) -> const float* {
    if (n_stages <= 1) return ver.tap_dev();
    if (!ver.gather_taps(df2.landing(), df2.device(), 0, rows, 0, df2.stream(), e)) return nullptr;
    return df2.landing();
};
```

Включение eager-режима (`generate.cpp:14791-14799`) — только `--serve`, только сплит, только явный
`--draft dflash2` (не `auto`), и обязателен `df2_chain && df2_on_last`:

```cpp
if (df2_chain && df2_on_last && strata::comm::split_dflash2::enabled()) {
    const auto sp_plan = strata::comm::split_dflash2::plan_pipeline_taps(
        split_at, (int) g.n_layers, (int) g.n_embd, df2.tap_layers(), o.draft_tap_block);
    ver.set_split_tap_forward(df2.landing(), df2.device());
    std::fprintf(stderr, "strata serve: STRATA_SPLIT_DFLASH2: head stage CUDA%d, forwarding %d/%d tap(s) (%.1f KiB/row) "
                         "from earlier stage(s) alongside boundary handoff\n", ...);
}
```

Планировщик при этом используется только для печати `forwarded_taps / total_taps` и `KiB/row` — на раскладку
он не влияет (раскладку задают `slot0`/`stage_layers` в момент захвата и сборки).

### 2.4 Prompt-путь: landing на 2048 строк и watermark по стадиям

Комментарий (`generate.cpp:14689-14691`):

```cpp
// DFlash2 prompt taps on a layer split.  Every stage's prompt path taps the requested layers it runs into its own staging and hands them to its
// on_taps callback (on that stage's thread).  The callback lands the rows in a landing [2048][taps][n_embd] on the drafter's card at their
// position, and the drafter's context is updated for every position all stages have delivered (in position order, the solo path's per-chunk calls).
```

Сам колбэк (`generate.cpp:14734-14752`):

```cpp
df2_stage_prefill(k).on_taps = [&, k](const float* taps, int64_t rows, int64_t pos0, std::string& e) -> bool {
    std::lock_guard<std::mutex> lk(dland.mu);
    const int64_t row = pos0 - dland.first;
    if (row < 0 || row + rows > 2048) { e = "DFlash2 prompt taps: rows outside the landing"; return false; }
    const size_t w = (size_t) dland.nt[(size_t) k] * N * 4;
    cudaError_t ce = cudaMemcpy2DAsync(dland.dev + ((size_t) row * ntot + (size_t) dland.slot0[(size_t) k]) * N, ntot * N * 4, taps, w, w,
                                       (size_t) rows, cudaMemcpyDefault, dland.cs[(size_t) k]);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(dland.cs[(size_t) k]);
    ...
    dland.reached[(size_t) k] = pos0 + rows;
    int64_t m = INT64_MAX;
    for (int j = 0; j < n_stages; ++j) if (dland.nt[(size_t) j] > 0) m = std::min(m, dland.reached[(size_t) j]);
    if (m > dland.flushed) {
        if (!df2.context(dland.dev + (size_t) (dland.flushed - dland.first) * ntot * N, m - dland.flushed, dland.flushed, e)) return false;
        dland.flushed = m;
    }
    return true;
};
```

Ключевые свойства: копия идёт `cudaMemcpy2DAsync` с pitch `ntot*N*4` (сразу в нужный слот строки), сразу
**синхронно** на copy-stream стадии (хост блокируется до конца копии — это отличие от decode-пути),
а `df2.context()` вызывается только на префиксе, который доставили **все** стадии (`min(reached)`), в порядке
позиций. Окно prompt-tap'ов — последние 2047 строк промпта (`generate.cpp:14756-14762`):

```cpp
// a request starts: the stages tap the last 2047 prompt rows (the solo path's window) and the landing starts over
auto df2_stage_prompt_taps_begin = [&](int64_t first) {
    ...
    for (int k = 0; k < n_stages; ++k) df2_stage_prefill(k).set_taps(df2.tap_layers(), first, 2048, o.draft_tap_block);
};
```

Когда копия выдаётся — в prefill, на границе чанка (`engine/src/prefill/prefill.cpp:8861-8870` в `main`; именно
этот хунк и есть коммит PR `3d2ceaa52`):

```cpp
#if defined(STRATA_HAVE_DFLASH2)
// Deliver this stage's prompt taps before handing off the chunk.
// The drafter's landing waits for every stage that supplies taps.
if (tap_rows > 0 && on_taps) {
    if (const cudaError_t status = cudaStreamSynchronize(m.cs); status != cudaSuccess) { ... }
    if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
}
#endif
```

В диффе PR видно, что до фикса доставка была привязана к loop-адаптеру (`if (tap_rows > 0 && on_taps &&
strata::kernels::loop_adapter().loaded())`) и стояла **под** `cudaStreamSynchronize` только для loop-ветки;
`3d2ceaa52` снял это условие: «Deliver this stage's prompt taps before handing off the chunk».

Захват строк на стадии — `df2_tap_rows(...)` из `Prefill` (PR добавляет block-input вариант):

```cpp
// block-input: input следующего слоя, буфер mixed
strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N,
                              (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, m.cs);
// output: завершённый выход слоя, буфер R, mean по HC-потокам
strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, ..., (int) HC, (int) tap_rows, m.cs);
```

(строки `s8211.diff:30522` и `s8211.diff:30797`; в `main` — `prefill.cpp:5697-5698` и `8763-8764`.)

### 2.5 Что гарантирует корректность

- **Слот/количество** — один источник: `tap_plan::slot0`/`stage_layers`; `tapping_chain()` (`verify.cpp:945-954`) проверяет,
  что каждая стадия цепочки держит свою долю и сумма равна `tap_total()`; иначе драфтер не стартует (`generate.cpp:14773`).
- **Байты** — копируются как есть (FP32), без конверсии и без перестановок; eager и обычный путь пишут один и тот же
  `[row][tap_total][n_embd]`.
- **Порядок** — на decode-пути его даёт барьер окна (все стадии вернулись); на prompt-пути — watermark `min(reached)`.
- **Единственность указателя** — landing фиксирован на всё время жизни драфтера: графы захвачены на него
  (`dflash2.cpp:1414-1416`: `else if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; ... }`).

## 3. Пошаговое состояние и графы

### 3.1 DFlash2: 32 int32 в mapped-памяти, читаемые ядром внутри графа

Шапка `dflash2.hpp:13-15`:

```cpp
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's keys stay outside
// it, so a rejected draft leaves nothing to roll back.  One CUDA graph per context-row count n = 1..8 holds the context update and the
// block; the host stages the positions and the anchor and waits for the 7 drafts.
```

Пошаговое состояние живёт в **pinned/mapped host memory** `h_meta_` (32 × int32) и пишется хостом непосредственно
перед запуском (`engine/src/core/dflash2.cpp:1426-1435`):

```cpp
const int64_t s = pos0 + n_new;
for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
h_meta_[16] = anchor;      // anchor token
h_meta_[18] = epoch_;      // ring tag epoch
h_meta_[17] = (int32_t) s; // позиция конца контекста
h_meta_[24] = anchor;      // embed ids: anchor + 7 mask-токенов
for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
```

Раскладка `h_meta_`: `[0..7]` — позиции строк контекста (с клампом на последнюю новую строку), `[8..15]` — позиции
строк блока, `[16]` — anchor, `[17]` — `pos0+n_new`, `[18]` — epoch тега ring'а, `[24..31]` — токены для embed
(anchor + 7 масок). Результат — тоже mapped: `out_tok_` («the select kernel writes the 7 picks here (host-visible)», `dflash2.cpp:422`),
читается после `cudaStreamSynchronize` (`1457-1470`).

Внутри графа первым ядром идёт **копирование mapped→device**:

```cpp
bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    cudaGraphExec_t& slot = tree_mode_ ? exec_tree_[n] : exec_[n];
    ...
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { ... }
    ...
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    ...
    ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
    if (fork_) cudaEventRecord(ev_join_, cs2_);
    if (ok) ok = record_block(cs_, err, false);
```

То есть в графе: `copy_i32_from_mapped` (32 int32), таблицы rope, затем контекст-апдейт и блок (опционально
форкаются на второй поток), плюс на широком commit'е отдельный block-only граф `exec_[0]`.
Захватывается один граф на `n_new = 1..8` (`prepare`), выбор — по `n_new` (`1418-1419`), запуск — один
`cudaGraphLaunch(ex, cs_)` (`1447`). Ничего не перехватывается на шаг: меняется только содержимое 32 int32
и 7 int32 результата в mapped-памяти.

Что **не** в графе (eager на хосте):

- `gather_taps` / `forward_stage_taps` — копии на `tap_cs_` стадий + ожидания событий (см. §2);
- flush контекста при `n_new > kRows` (`wide`): `context(taps, n_new, pos0, ...)` выполняется эагерно, затем
  block-only граф (`1409-1413`);
- отложенные строки (`defer_rows`/`catch_up`) — pinned host ring на 2048 позиций (`dflash2.hpp:80-94`):

```cpp
/// DEFERRED CONTEXT (batch slots): a round with no spare window rows needs no draft, so a slot's drafter skips its forward work for that round.  The committed
/// rows' taps wait in a pinned host buffer instead (last 2048 positions of one contiguous run, allocated at the first deferral); catch_up replays
/// them through context() (the same kernels, in order, so the ring ends up as if every row had been taken at once) when spare rows return.
```

- ring log / rebuild (`begin_request`, `copy_state_from`), статистика, политика окна.

### 3.2 MTP-цепочка: граф на окно + граф на шаг

Для пайплайна (`--pipeline-windows`) MTP-драфтер захватывает **два семейства графов** (`mtp.hpp:199-226`;
`prepare_chain` — 207-208):

```cpp
/// Capture the round graphs for T = 1..max_t and every step graph now (a capture syncs the drafter's stream).
bool prepare_chain(std::string& err);
/// The catch-up over T cells from `p` (as draft()), then `n_out` outputs from row `a`: output j is the chain's
/// own pick, and step j (1 <= j <= n_force) takes force[j - 1] as its input token instead of output j - 1.
bool chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out,
                  int n_early, std::string& err);
/// More outputs of the last chain, up to `n_out` in all: its next steps queued behind the ones already launched (a
/// step is a graph of its own and every step's cell was staged by chain_launch), each with its event.
bool chain_extend(int n_out, std::string& err);
```

Пошаговое состояние — снова mapped host arrays, всё пишется до запуска (`mtp.cpp` `chain_launch`):

```cpp
auto put = [&](int row, int64_t cell) {
    h_step_[row * 4 + 0] = (int32_t) cell;
    h_step_[row * 4 + 1] = (int32_t) (cell + 1);
    h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
    h_step_[row * 4 + 3] = (int32_t) (cell + 1);
    for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
};
for (int t = 0; t < T; ++t) { h_tok_[t] = tokens[t]; put(t, p + t); }
put(2 * max_t_ - 1, p + a);                                      // output 0's cell
for (int j = 1; j < max_t_ - 1; ++j) put(max_t_ + j - 1, p + a + j);   // клетки будущих шагов — заранее
for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
h_row_[0] = a;
h_row_[1] = 0;
std::atomic_thread_fence(std::memory_order_seq_cst);
if (!stage_source_R(T, err)) return false;
...
bool ok = cudaGraphLaunch(round_exec_[T], cs_) == cudaSuccess;
for (int j = 1; ok && j < n_out; ++j) { ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess; ... }
```

Итого: `h_tok_` (T токенов окна), `h_step_` (по 4 int32 на строку: cell, cell+1, cell+1 делить на 4, cell+1 —
позиции/rope/conv-фаза), `h_pos_` (позиция на голову внимания), `h_force_` (16 teacher-forcing токенов, −1 = нет),
`h_row_` (anchor-строка). Управление цепочкой (`chain_extend`, `chain_poll`, `chain_outputs_ready`) — eager на хосте,
каждый шаг — свой граф со своим событием. Спекулятивные/отвергнутые клетки не откатываются:
«simply overwritten when their positions are processed again» (`mtp.hpp:18`).

### 3.3 Окна верификатора и пайплайн

Окна верификатора тоже графы: `pl_prepare` прогоняет `v.capture_all(e)` по всем стадиям и обеим чётностям
(`generate.cpp:14960-14967`), а пайплайн запускает их как `pl_launch`/`pl_commit_async`. Т.е. в пошаговом
цикле пайплайна на хосте остаются: выбор размера окна, гейт спекуляции, порядок запусков, ожидания событий,
snapshot/откат.

### 3.4 Сводка «в графе / вне графа»

| | DFlash2 (наше сравнение) | MTP-цепочка Strata |
| --- | --- | --- |
| В графе | `copy_i32_from_mapped` (32 int32), rope-таблицы, context-update, block | round-граф (catch-up по T клеткам) и step-граф (один шаг) |
| Пошаговое состояние | 32 int32 mapped (`h_meta_`) + 7 int32 результата (`h_out_`) | `h_tok_`/`h_step_`/`h_pos_`/`h_force_`/`h_row_` — mapped |
| Вне графа | tap-копии стадий, flush контекста при `n_new > kRows`, deferred ring, ring log | staging source-строк (`stage_source_R`), `chain_extend`/`poll`, откат |
| Указатели | landing фиксирован на всю жизнь (`graph_taps_`), иначе ошибка | буферы фиксированы на load/bind |

## 4. Вариант MTP на первой стадии (`STRATA_MTP_STAGE0`)

### 4.1 Зачем

`generate.cpp:7325-7334`:

```cpp
// 0.1.44: the drafter on the FIRST stage's card, for a two-stage pipelined decode.  Its chain then runs while that card is idle
// (stage 0 has finished the window the chain follows), not beside the last stage's window on the last card, where the two
// streams share the card and each takes ~2x as long (stage-1 window 11 -> 25 ms, chain 7 -> 21 ms, 2x R9700).  The chain's
// source rows are copied over once per chain (stage_source_R), the draft head's rows once at load.
const bool mtp_first = [&] {
    if (!mtp_first_ok || o.pipeline_windows < 2 || stages.empty() || batch_blocks_pw) return false;
    const char* e = std::getenv("STRATA_MTP_STAGE0");
    if (e != nullptr) return std::atoi(e) != 0;   // 0 keeps the drafter on the last card, 1 asks for the first
    return mtp_first_default_on();
}();
```

`mtp_first_default_on()` — `true` только для HIP на gfx12 (`generate.cpp:2956-2964`), т.е. на NVIDIA это opt-in.
Пользовательская документация: `docs/MULTI_GPU.md:193-194` —
«**Draft layer placement:** with the pipeline on, the draft layer loads on the first card, whose window has finished when the
chain starts. `STRATA_MTP_STAGE0=0` keeps the old place.»

### 4.2 Гейты

`mtp_first_ok` (`generate.cpp:7128-7134`): нужен `--mtp` и `--spec >= 2`, **и** subset-файл draft-head'а
(`draft_vocab.bin` в `--mtp DIR` или явный `--mtp-draft-vocab`), и `STRATA_MTP_FULL_HEAD!=1`:

```cpp
const bool mtp_first_ok = [&] {
    if (o.mtp.empty() || o.spec < 2) return false;
    if (const char* fh = std::getenv("STRATA_MTP_FULL_HEAD"); fh != nullptr && fh[0] == '1') return false;
    std::error_code ec;
    return o.mtp_draft_vocab.empty() ? std::filesystem::exists(std::filesystem::path(o.mtp) / "draft_vocab.bin", ec)
                                     : std::filesystem::exists(o.mtp_draft_vocab, ec);
}();
```

Плюс `--pipeline-windows >= 2`, не `--batch`, и snapshot GDN должен влезть в VRAM (иначе «the decode stays serial», §4.4).

### 4.3 Что приходится копировать

1. **Source-строки** — финальный multi-stream residual последней стадии, `[T][hc][n_embd]` float32.
   `MtpDrafter::stage_source_R` (`mtp.cpp:2438-2449`):

```cpp
bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    if (cudaMemcpyAsync((void*) window_R_, src_R_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}
```

   Это **device-to-device** `cudaMemcpyAsync` на потоке драфтера; при драфтере на другой карте драйвер сам
   делает peer-копию. Вызывается из `chain_launch` (раз на цепочку) и из `draft_long`. Стоимость измеряется
   и печатается (`ms_src`/`n_src`):

```text
strata pipeline: drafter on CUDA%d: %.3f ms of host time per chain launch (%.3f ms of it staging the source rows, %lld times so far)
```

   Размер строки: `hc * n_embd * 4` = 4 × 2048 × 4 = **32 КиБ/строка**; окно 8 строк — 256 КиБ на цепочку.
   Плюс сами токены окна — они уже на хосте (`h_tok_`), отдельного канала не нужно.

2. **Строки draft-head'а** — один раз при загрузке: `mtp.bind(..., pipe ? pl_mtp_R : ver.final_R_all(), err)`
   (`generate.cpp:14674-14675`), где `pl_mtp_R` — буфер драфтера на его карте (`generate.cpp:14645-14652`).
   Draft-vocabulary — subset-файл (§4.2); при `--draft dflash2` вместо MTP head берётся из `share_head` (`DF-05`).

3. **Промпт-путь** (только при пайплайновом чтении промпта) — на каждое окно драфтер получает
   `v.final_R(0)` последней стадии и токены со сдвигом +1 (`generate.cpp:22377-22385`):

```cpp
for (int t = 0; t < w.T; ++t) nx[(size_t) t] = (int32_t) cur[(size_t) (w.q + t + 1)];
// the drafter shares stage 0's card: no stage-0 window may still be in flight when its
// prefill waits on the host (see serve_stage0_to_end)
if (mtp_first && !serve_stage0_to_end()) return fail(e);
if (!mtp.prefill(v.final_R(0), nx.data(), w.T, w.q, e, false)) return fail(e);
{
    const strata::core::OnDevice on(mtp.device());
    cudaEventRecord(pl_mtp_ev[f1 & 1], mtp.stream());
}
```

   Событие `pl_mtp_ev[parity]` нужно, чтобы следующее окно той же чётности не перезаписало строки, пока драфтер
   их читает (`cudaStreamWaitEvent(v.stream(), pl_mtp_ev[l1 & 1], 0)`, `22363-22366`).

### 4.4 Дублируемое состояние для отката

1. **Два верификатора на стадию** (чётности) — `--pipeline-windows` держит второй набор `ver_b` на каждой стадии
   (`generate.cpp:14620-14661`, `PV[2][2]`): входы коммита окна остаются в его чётности, поэтому коммит можно
   «переиграть» с настоящим числом принятых строк.
2. **Снапшоты GDN-состояния** — главная цена отката (`generate.cpp:14898-14903`):

```cpp
// --pipeline-windows 2: stage 0's GDN state before a speculative commit, restored when the guess was wrong.
// Window W reads the state its snapshot must hold and no window writes it (only commits do), so it is copied
// on a side stream while W runs, into the buffer of W's parity, and only W's speculative commit waits for it
// (STRATA_PIPELINE_SNAP_OVERLAP=0: one buffer, copied on the critical path).
```

   Буферы — `buf[2]` на каждую front-стадию, размер `gdn_snapshot_bytes(ss)` =
   `gdn_alloc * (ssm_state_size * ssm_v_heads * ssm_state_size + ssm_conv_channels * (ssm_d_conv - 1)) * 4`
   (`generate.cpp:7446-7448`); в документации — «two copies of the first card's recurrent state (about 3 MiB per GDN layer it runs)»
   (`MULTI_GPU.md:198-199`). Если не влезает: «the GDN snapshot of stage %d (%.1f MiB) does not fit; the decode stays serial».
3. **Откат окна** (`generate.cpp:24671-24683`): «the front stages B never ran on take A's real commit now; those it did run on
   are undone (snapshot restored, the commit replayed) once it has stopped». Дальше — перезапуск окна из настоящих токенов.
4. **Состояние самого драфтера не откатывается**: кольцо держит только закоммиченные строки, ключи блока — вне кольца
   (`dflash2.hpp:13-14`), у MTP — «simply overwritten when their positions are processed again» (`mtp.hpp:18`).

### 4.5 Документированные отказы и режимы отказа

1. **Зависание пайплайнового чтения промпта** — `generate.cpp:22322-22328`, со ссылкой на issue **#5147**:

```cpp
// The drafter's prefill blocks this thread until its stream is idle (on HIP, MtpDrafter::prefill syncs
// once per group whatever its `sync` says: prefill_per_group_sync, src/core/mtp.cpp).  With the drafter
// on the first card (mtp_first) a stage-0 window still in flight spins on that GPU for doorbells only
// this thread serves, so a prefill called beside it never returns: the prompt read stopped for good at
// its first window (0.1.56, gfx1201 + gfx1030, --pipeline-windows 2, issue #5147).  Serve stage 0 to its
// end first; the rest of the read keeps both stages overlapped.
```

   Лечение — `serve_stage0_to_end()` (`22329-22339`): перед каждым `mtp.prefill` довести все запущенные окна
   стадии 0 до конца (`service`/`done`/`pl_finish`), «The tokens are unchanged: the same windows, in the same order,
   only served a little earlier».
2. **Драфтер на последней карте без стадии 0** — предупреждение #2637 (`generate.cpp:7201-7207`): цепочка
   делит карту с окном, «the pipeline lost to the serial loop on 2x R9700 before 0.1.44».
3. **Статус в реестре настроек** (`terminal/data/settings-register.json`, запись `STRATA_MTP_STAGE0`):
   `"status": "research"`, `"note": "[reviewed] Overlap option reported slower on Turing; no engine verdict.
[phaseA-tests/_issues_dump/3497.md:8]"` — т.е. единого вердикта движка нет (привязку заметки к `MTP_STAGE0`
   считаем вероятной, но не подтверждённой: файла `phaseA-tests/` в дереве нет).
4. **Доля откатов** нигде не задокументирована числом — она **считается и печатается**:

```text
strata pipeline: %lld windows in %.0f ms (%.2f ms/window): %lld speculative, %lld on the path, %lld rolled back, %lld below the gate (%s);
%lld chains, %.2f outputs each%s; %lld lookup-run windows
```

   (`generate.cpp:24740-24745`; `pl_undo` — это и есть счётчик откатов). Видно это только при `STRATA_PIPELINE_DEBUG=1`
   (`generate.cpp:706-712`: «every STRATA_PIPELINE_* test and tuning variable ... is read only with STRATA_PIPELINE_DEBUG=1»;
   то же в `MULTI_GPU.md:203`).
5. **Гейт спекуляции** (сколько окон вообще стоит запускать вперёд) калибруется на ходу по собственной оценке
   `p_on`; стартовая таблица — из замера на 2×RTX 3090 (`generate.cpp:24004-24015`):

```cpp
static const double prior[11] = {0.02, 0.06, 0.11, 0.18, 0.27, 0.38, 0.48, 0.60, 0.75, 0.92, 0.75};
// it starts from what 2x RTX 3090 measured on the Swift IQ3_S pack (the estimate runs high from 0.2 to 0.8:
// 0.5-0.6 was on the path 4 times in 10) with the weight of 24 windows a row
```

   То есть «доля попаданий» в лучшем случае ~0.92 в верхнем дециле и ~0.4 при `p_on ≈ 0.5` — остальное откат.
6. **Приёмлемость MTP** (для масштаба): `docs/QWEN4_35B.md:191` — «Draft acceptance is 40.3% at `--spec 4`
   (129 drafts, 52 accepted in the smoke request)».

## 5. Сравнение с нашей схемой

### 5.1 Что у нас (по нашим же документам)

`docs/WIDE64.md` §6 (audit DFlash2 в PP): драфтер на последней стадии, **0.23 ГБ на карту** («INT4 weights,
ring 2112 rows, 2048 prefill tap rows»), taps берутся из HC-микса `x_` слоёв **{20,24,28,32,36}**
(`flash_dfl.cuh:17`, `TAPL`), кольцо `tring[512][5][2048]`, сбор `k_tap_gather`. На стенде 20/20 (все пять
tap-слоёв на последней стадии) после снятия гейта выход **8/8 совпадал** с MTP-армом — но лишь потому, что
драфтер ещё не был подключён к батчевому шагу; после подключения (`FLASH_DFLASH_PP=1`) приёмлемость 2.5 %
(51/2067) и 20.7 % на одном черновике против 79.3 % в TP2, при том что позиции, `ctx_pos` и `ring.tag` совпадают.
Причина по нашим же логам — «tap-строки в PP приходят иные: расходится путь захвата/сборки tap» (`WIDE64.md:295-298`).
Шаг драфтера сначала жил внутри захваченного батчевого графа, из-за чего host-состояние (`dfl_->ctx_pos`, per-step
счётчики) **замораживалось на момент захвата** (`WIDE64.md:236-239`); рабочий вариант — вынести пошаговый
протокол из графа (шаг eager после графа). Их же вывод: «Для PP нужен транспорт tap-строк со стадии-владельца
в fp32 ..., а не локальный пересчёт на последней стадии» (`WIDE64.md:300-301`).

### 5.2 Таблица

| | Strata (DFlash2 на сплите) | Наша схема |
| --- | --- | --- |
| Где живёт драфтер | head-стадия, целиком, ~1.2 ГиБ VRAM (pack + ring + head + 0.1 GiB staging) | последняя стадия, целиком, 0.23 ГБ/карту + 0.25 ГБ pinned host |
| Покрытие tap'ов | все tap-слои модели; недостающие приходят со стадий | только слои последней стадии ({20,24,28,32,36} при 20/20); при 23/17 слой 20 остаётся на стадии 0 и локально недоступен |
| Транспорт | fixed landing `[row][tap_total][n_embd]` FP32 на карте драфтера; per-stage `tap_cs_`+event; eager-копия на hand-off; `gather_taps` только ждёт события | нет транспорта: захват локальный (нужен канал `pp_din_/pp_dout_`, по нашему плану) |
| Пошаговое состояние | mapped host `h_meta_` 32×i32, читается ядром **внутри** графа | вынесено **из** графа (шаг eager), иначе ctx_pos замерзал |
| Графы | 8 графов на `n_new=1..8` + block-only; графы MTP: round(T) + step(j) | батчевый граф захватывает `dfl_batch` целиком — корень бага |
| Откат состояния | кольцо только из закоммиченных строк, откат не нужен; wide-commit `>kRows` флашит контекст eager'но | resync по `dfl_catchup` (open) |
| Совместимость с пайплайном | несовместимо, когда DFlash2 — единственный драфтер; с `--draft-fallback mtp` пайплайн жив, но черновики даёт MTP | сплит есть, пайплайна окон нет |
| Цена | tap-трафик: 0 при 20/20, 16 КиБ/строка при 12,28 (≤ половины hand-off); драфтер не может начать до конца окна последней стадии | 0 PCIe на taps, но неполный набор tap'ов → падение приёмлемости; либо ручной канал |

### 5.3 Что стоит скопировать (2 пункта)

**1) Контракт tap-транспорта, а не сам код.** Фиксированный landing `[row][tap_total][n_embd]` FP32 на карте
драфтера + один общий план `slot0/stage_layers` (один источник истины для захвата, укладки и размера буфера) +
на каждой стадии свой copy-stream и событие; потребитель только ждёт события (`cudaStreamWaitEvent`) и никогда
не блокирует хост; копия ставится в очередь в момент hand-off стадии-производителя, а не в момент, когда драфтеру
она понадобилась. Для prefill — watermark `min(reached)` по стадиям: контекст обновляется только доставленным
префиксом в порядке позиций. Это ровно то, что закрывает наш открытый пункт «транспорт tap-строк со стадии-владельца»,
и переносится в наш `pp_din_/pp_dout_` почти без изменения формы (у нас `[rows][1][DH]` на строку — 4 КиБ).

**2) Пошаговое состояние через mapped-память + одно копирующее ядро в начале графа.** Strata не держит
per-step состояние «вне графа» и не перехватывает граф: хост пишет 32 int32 в pinned mapped-буфер, первым
ядром графа идёт `copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_)`, результат читается из mapped-памяти после
синка. Это дешевле, чем наш eager-шаг: один запуск графа, ноль перехватов, но и ноль замороженного состояния;
плюс жёсткая проверка «the taps buffer moved after capture» гарантирует, что landing не переедет под графом.

## 6. Чего в PR нет

1. **Самого сплит-транспорта в диффе нет.** `split_dflash2.hpp`, `set_split_tap_forward`, `forward_stage_taps`,
   `gather_taps` (межстадийная часть), `STRATA_SPLIT_DFLASH2` — всё это в `main` (реестр настроек:
   `first_commit 44b6373362`, 2026-12-08), но не в PR #8211. PR даёт: Qwen4-пак и block-input taps (`af12e0d01`),
   доставку prompt-tap'ов на hand-off чанка (`3d2ceaa52`), очистку deferred span (`7382acda8`), выравнивание
   `dland.slot0/nt` на `tap_plan` и формулировку гейта против `--pipeline-windows`.
2. **Нет пользовательской документации.** `STRATA_SPLIT_DFLASH2` есть только в `docs/SETTINGS.md:592` со ссылкой
   «-»; `STRATA_DF2_STAGE` не документирован вовсе (реестр: `"status": "research"`, `"note": "[auto] not documented for users"`);
   в `docs/MULTI_GPU.md` про сплит-драфтер DFlash2 нет ни строки (только «draft layer» и `STRATA_MTP_STAGE0`).
3. **Планировщик `eager_forward_eligible` не используется в проде** — только в юнит-тесте; условия продублированы
   в `forward_stage_taps`. То есть «планировщик» здесь — документация в виде кода.
4. **Нет теста самого сплит-транспорта.** Единственное, что проверяется, — геометрия плана (`test_split_dflash2_plan` в
   `engine/tests/comm/test_uniep_multicast_determinism.cpp`), без GPU и без проверки, что eager-копия и
   `gather_taps` дают те же байты, что одиночная карта. Паритетной планки «tap-строки бит-в-бит» в коде нет —
   есть только «bytes are copied as they are» и порядок слотов.
5. **Нет измерений `STRATA_SPLIT_DFLASH2`.** Ни в `docs/bench-results/`, ни в PR-комментариях (30 комментариев —
   только валидация ядер/железа). Есть лишь сообщение при старте: «forwarding %d/%d tap(s) (%.1f KiB/row)».
6. **Ссылка на несуществующий документ:** `generate.cpp:7181` отправляет читателя к `RESULTS-DF2MGPU.md`,
   которого в дереве нет (404 на raw по `docs/`).
7. **Eager-путь ограничен**: только `row0 == 0 && dst_row0 == 0 && rows <= tap_fwd_rows_`; батчевые записи
   (`batch_rec_`) исключены; `df2_first` (драфтер на первой стадии) несовместим с `STRATA_SPLIT_DFLASH2`,
   и последняя стадия никогда не форвардит (её `device_ == tap_fwd_dev_`), т.е. при `df2_first` её строки
   всё равно копируются в конце через `gather_taps`.
8. **Prompt-путь синхронный**: `cudaMemcpy2DAsync` + `cudaStreamSynchronize` на каждый чанк каждой стадии —
   хост блокируется; асинхронность (как на decode-пути) не сделана.
9. **Провенанс PR неясен**: `merged: false`, но содержимое коммитов присутствует в `main` (`prefill.cpp:8861-8870`
   совпадает с хунком `3d2ceaa52`). Т.е. по одному PR нельзя сказать, что именно «влилось» — нужен `main`.

## Источники

- PR #8211: https://api.github.com/repos/Niko1221/Strata/pulls/8211 ; `.diff` (2.7 МБ), commits, files, issues/comments, pulls/comments
- main: https://raw.githubusercontent.com/Niko1221/Strata/main/{docs/MULTI_GPU.md, engine/src/comm/split_dflash2.hpp, engine/include/strata/core/{tap_plan.hpp,dflash2.hpp,mtp.hpp,verify.hpp}, engine/src/core/{verify.cpp,dflash2.cpp,mtp.cpp}, engine/src/program/generate.cpp, engine/src/prefill/prefill.cpp, engine/tests/comm/test_uniep_multicast_determinism.cpp, terminal/data/settings-register.json, docs/SETTINGS.md, docs/QWEN4_35B.md}
- наша сторона: `/data/qe-wt/mig230/docs/WIDE64.md` §6, `docs/CHECKPOINT.md`
- коммиты PR, на которые есть ссылки: `af12e0d01`, `3d2ceaa52`, `7382acda8`
