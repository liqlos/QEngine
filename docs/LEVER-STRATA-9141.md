# LEVER-STRATA-9141: prefix CoW и ITL-бюджет prefill у Strata против нашего PF-TIMER

**Дата:** 2026-12-14. **Источник:** [PR #9141](https://github.com/Niko1221/Strata/pull/9141) (open, head `a498c31e6c`, база `7db50583b`; 169 файлов, +29 427/−2 774) и связанные #9041 (busy-aware piece cap), #9082 (Green Contexts), #9057 (shared paged KV + CoW), #4224 (parked dedup).
**Наше дерево:** `/home/aleksei/Projects/homelab/ai/qengine`, ветка `feat/w64-pp`, read-only. GPU/docker не запускал — ниже код PR и его же документированные замеры; наши числа — из `docs/PF-TIMER.md`, `docs/PR-DESCRIPTIONS.md`, `src/flash/flash_capi.cpp`.

## 0. TL;DR

1. **Prefix CoW — не копия, а разделение физических страниц.** Одна KV-арена на стадию, страница = 4 ячейки = 4 224 B на слой (int8), `refcount[phys]` + int32 `page_table` на сессию. `share_prefix` = `refcount++` + H2D-слайс таблицы (0 байт KV). D2D-копия страницы (4 224 B × n_qsa_layers) — только когда пишущий задевает частично-разделённую страницу.
2. **ITL-бюджет у них иной по природе.** Размер куска = `T_ms × измеренный tok/s` (EWMA 0.5, seed 15 000 tok/s, align 256, floor `max(512, stream_floor)`), применяется к `lend()` **и** `read_part()`, только пока хоть один слот декодирует; в простое — полный чанк. У нас слайс — константа `FLASH_PF_SLICE=2048` строк и применяется всегда, включая простой.
3. **`168.5 → 73.9 ms` — не ITL-бюджет.** Это Green Contexts (#9082: 168.5→105.2 ms) + Tier-2 prefill-ядра (MXFP8 + `split3+u16`: →73.9 ms). Собственный замер ITL-бюджета (#9041) другой: freeze 1 060.9→282.9 ms, и получен он **срезкой `lend()`**, а не строк.
4. **Наш отказ и их выигрыш — разные механизмы.** У нас волна стоит ~0.55 s независимо от строк (`tail_cheap()` = false при `cold_bytes` 14–16 GB/карту), поэтому резка строк умножает число волн. У них кусок пропорционален токенам, а freeze падает потому, что перестаёт вытесняться expert cache.
5. **Одно, что пробовать:** busy-only + rate-derived cap на `lend()`/волну в `ppb_submit` (`src/flash/flash_capi.cpp:4116-4121`), а не `min(b, FLASH_PF_SLICE)` для каждого батча.

## 1. Какое число откуда (не путать)

| Number | Source in PR | What it measures | Mechanism |
|---|---|---|---|
| 168.5 → 73.9 ms | Axis 4, `UD-Q4_K_XL`, arm `Mega T2 (MXFP8 + split3+u16 PF) + Green` | max decode freeze, 3 slots decoding + 16K admit | Green Contexts (**spatial** SM split) + faster prefill kernels |
| 168.5 → 105.2 ms | same table, `Green Contexts only` (#9082) | same | spatial only; cost: −10 % agg tok/s |
| 1 060.9 → 282.9 ms | #9041 body, `--batch 4`, borrow mode, RTX 5090 | worst-case freeze (`bg_max_gap_ms`) with `STRATA_BATCH_ITL_TARGET_MS=100` | **lend cap** (3 289 → 834–851 borrowed slots) |
| 1 060.5 → 184.4 ms | #9041 | window p99 ITL, same arm | same |
| 190.9 / 238.3 tok/s, 94 % reuse | community receipt, 2×3090 `--layer-split 20`, 10 377 req | production p50/p90 decode throughput, prefix reuse | long sessions, cheap reuse — не про freeze |

**Осторожно:** фраза в §Axis 4 «Prefill runs in smaller chunks» относится к Tier-2-чанкам и Green Contexts; `STRATA_BATCH_ITL_TARGET_MS` в этом стенде не участвовал. Складывать 73.9 ms и ITL-бюджет нельзя.

## 2. Prefix CoW: что именно copy-on-write

| Aspect | Implementation |
|---|---|
| Arena | `SharedKvArena` (`engine/include/strata/core/shared_kv_pool.hpp`): один физический буфер на GPU-стадию, `total_pages × page_size` ячеек, все QSA-слои стадии |
| Page | `page_size = 4` ячейки = один indexer block, все KV-головы, K и V: **4 224 B int8 на слой** (`kv_stream.hpp:5`): `k_q`/`v_q` по 2 048 B + `k_scale`/`v_scale` по 64 B |
| Indirection | у сессии свой `SharedKvBinding`: pinned `host_page_table` + `dev_page_table` по **фиксированному** адресу (захваченные CUDA-графы остаются валидны) |
| Sharing | `shared_kv_share_prefix` (`shared_kv_plan.hpp:185`): `refcount++` для страниц `[0, ceil(upto_cells/4))`, затем H2D-слайс int32-таблицы. **0 байт KV, 0 дублей VRAM** |
| Когда копия | `prepare_write` (`shared_kv_plan.hpp:124`) перед **каждой** записью prefill/decode в `[pos0, pos0+n)`: страница с `refcount > 1` получает свежую физическую; D2D-копия только если граница страницы частичная (частичная голова/хвост) |
| Что копируется | `copy_physical_page_d2d`: все `n_qsa_layers` × все массивы стадии, по одному `cudaMemcpyAsync` на массив (для int8 — 4 на слой) |
| Admission | `SharedKvAdmission` (`shared_kv_plan.hpp:282`): `clone = (max_new > 1 && !cow)`; без CoW требуется `2 × prefix_pages`, с CoW — `prefix_pages` |
| План VRAM | `mult = prefix_cow_enabled() ? 2 : min(batch+1, 4)` (`generate.cpp`, ~27303) |
| Гейты | `STRATA_SHARED_KV_POOL=1`, `STRATA_PREFIX_COW=1` (по умолчанию включён вместе с пулом), `--serve --batch ≥ 2`, `kv_resident ≤ 0`, не elastic, не `split_same` |

Ключевое: у Strata page table уже был (KV стримится блоками, `page_table[block]` — карта резидентности), поэтому CoW лёг в существующую адресацию. Отсюда и «94 % cache reuse» бесплатны: переиспользование = `refcount++`, а не копия.

## 3. ITL-бюджет: вычисление и исполнение

```c
// engine/include/strata/program/batch_read.hpp
int64_t busy_piece_cap(int64_t chunk, double target_ms, double tok_s,
                      int64_t min_tokens, int64_t align) {
  if (!(target_ms > 0) || !(tok_s > 0)) return chunk;   // выключено -> чанк
  double want = target_ms * tok_s / 1000.0;             // 100 ms x 18 000 = 1 800
  int64_t c = want >= chunk ? chunk : (int64_t) want;
  c = c / align * align;                                // вниз до 256
  c = std::max(c, std::max(min_tokens, 1));             // floor 512 / stream_floor
  return std::min(c, chunk);
}
```

| Question | Answer |
|---|---|
| Источник дедлайна | измеренная скорость чтения: `itl_rate` = EWMA (вес 0.5) по кускам, где `piece_tokens == pc`; seed `kItlSeedTokS = 15 000`; стенное время — `Clock::now()` вокруг `run_conc` |
| Гранулярность | `align = 256` токенов; floor `max(512, Prefill::stream_all_min_tokens())` или `STRATA_BATCH_ITL_MIN_CHUNK` |
| Что режется | `lend()` (занимаемые под prefill слоты expert cache) **и** `read_part()` (длина читаемого куска) — оба через `itl_cap_chunk()` |
| Когда включено | `itl_eligible = target>0 && batch>0 && !piped && stages.empty() && !prefill_head_alias && !(conc1 && no_prefill_borrow)`, плюс `batch_on()` (≥1 слот декодирует) |
| Простой | не режется: полный чанк, `0-ULP` и бит-в-бит (`16K: 1 001.6 / 1 003.5 ms`, один greedy SHA) |
| Переполнение куска | кусок не прерывается: он дочитывается; упавшая скорость понижает `itl_rate` → следующий кусок меньше. Между кусками декод идёт `STRATA_BATCH_DECODE_SHARE (0.5) × piece_ms` |
| Цена | TTFT допущенного промпта 1 019 → 3 783 ms (1 330 ms из них — намеренная уступка декоду) |

Проверка формулы по тестам PR (`batch_read_test.cpp`): `16384@100 ms/18 000 tok/s → 1 792`; `8192 → 1 792`; `10 ms → 512` (floor); `min=4096 → 4096`; `5000 ms → 16384` (чанк).

## 4. Наша сторона против их

| Aspect | Ours (`feat/w64-pp`) | Strata #9141 |
|---|---|---|
| Единица переиспользования | host-блоб `Seg` в пуле `hpool`, бюджет `FLASH_PREFIX_GB` (по умолчанию 8 GB) | физические страницы VRAM + page table |
| Как переиспользуется | пин: `pin_prefix()` копирует KV **D2H** (`flash_capi.cpp:2504`, `xfer(..., true)`); попадание: `xfer(..., false)` — **H2D** всего префикса (`:6826`, `n_pin_hit++`) | `refcount++` + int32-таблица; копия только на дивергенции |
| Счётчики | `pinstat::Counters` (`src/pin_stats.h`): `starts/pin_full/conv_full/partial/miss/saved/missed`; reuse % = `saved/(saved+missed)`; JSON `pin: {...}` (`flash_capi.cpp:9879`) | `SharedKvStats`: `cow_page_copies/prefix_share_calls/prefix_shared_pages/evict_*` |
| Слайс | `FLASH_PF_SLICE=2048`, `mbmin = pf_slice` при `pf_timer`, `b = min(b, pf_slice)` для **каждого** батча (`flash_capi.cpp:4116-4121`) | `T × rate`, только busy, floor 512, align 256, к `lend()` и `read_part()` |
| Дедлайн | серверный предикат `itl_due()` по `FLASH_PF_ITL_MS=120` (возраст старейшего токена), ровно один decode-раунд | бюджет внутри движка, размер куска; раунд — по `decode_share` |
| При переполнении | волна доходит до конца; инвариант `ITL + S + D` (`docs/PF-TIMER.md` §3) | кусок доходит; следующий меньше (feedback через rate) |
| Измерено | paced: p50 −12 %, p95 −17 % (CI включают 0); burst: **p50 +4.58 % (хуже), p95 −7.50 %**, tasks/h +2.85 % (CI 0) → гейт не взят | #9041: freeze −73 % (3.75×), p99 ITL −83 % (5.75×), TTFT 1 019→3 783 ms |
| Адресация KV | `page_table` нет ни в одном файле `src/`; KV слота = непрерывный регион от `base`; VMM есть (`cuMemAddressReserve`/`cuMemMap`, `flash.cu:1176-1187, 4093-4105`) | page table фиксированного адреса |

## 5. Почему `168.5 → 73.9 ms` — не тот механизм, который у нас не заплатил

Их число собирается из двух рычагов, ни один из которых не является временной нарезкой:

* **spatial** — Green Contexts (#9082): декод получает собственный набор SM (`cuGreenCtxStreamCreate`), prefill — свой; декод не останавливается вообще, freeze 168.5→105.2 ms ценой −10 % aggregate tok/s;
* **capacity** — ITL-бюджет (#9041) режет `lend()`: занятых слотов 3 289 → 834–851, expert cache декодирующих слотов больше не вытесняется, доля декод-шагов на CPU-экспертах падает 100 % → 8.3 %, freeze 1 060.9 → 282.9 ms.

Наш PF-TIMER — третий класс: **временная нарезка** (волна prefill → один decode-раунд → снова волна). Почему он не заплатил:

1. Волна у нас стоит ~0.55 s **независимо от числа строк** — каждая карта заново переливает 14–16 GB host-backed экспертов (`docs/PREFILL-SCHED.md:75`, `flash_capi.cpp:4135`); `tail_cheap()` (`flash_capi.cpp:936-938`) истинен только при `cold_bytes ≤ 10 GB`. Значит `FLASH_PF_SLICE` не сокращает стойло, а умножает число стоек.
2. `mbmin = pf_slice` при `pf_timer` навязывает 2048 строк и **в простое**: холодный промпт платит лишними переливаниями (`docs/PF-TIMER.md` §6.2). Это видно как burst p50 +4.58 %: при burst декод либо отсутствует, либо очередь длинная — платим, не получая p95.
3. Их кусок пропорционален токенам (веса резидентны), поэтому `T × rate` — осмысленная единица. У нас цена волны нелинейна по строкам.

Итог: `168.5 → 73.9 ms` повторяет их рычаги (spatial + resident-expert capacity), а не нашу срезку. **Green Contexts нам недоступны:** фича CUDA 12.4+ для CC 9.0+ (3090 = sm_86), в их коде — `cuDeviceGetDevResource(SM)` с отказом «unsupported GPU»; альтернатива для 2×3090 — capacity-рычаг.

## 6. Предложение: что менять у нас

### P1 (одно, что пробовать): busy-only + rate-derived cap на волну и на `lend()`

`src/flash/flash_capi.cpp`, `ppb_submit` (4116-4121). Сейчас:

```c
static const int pf_slice = std::max(PFM, env_int("FLASH_PF_SLICE", 2048));
static const int mbmin = env_int("FLASH_PPB_MB_MIN", pf_round ? pass_rows : (pf_timer ? pf_slice : 4096));
if (pf_timer) b = std::min(b, pf_slice);          // и в простое тоже
```

Предлагается:

1. `mbmin` при `pf_timer` вернуть к 4096 (idle-волна как у baseline — их «idle 0-ULP invariance»);
2. держать EWMA `rows_per_ms` по фактическим волнам (`ppb_ms/ppb_tok` уже есть) и считать `pf_cap = clamp(FLASH_PF_ITL_MS × rows_per_ms, max(PFM,512), pf_slice)`, align до `PFM`;
3. применять `pf_cap` **только при `busy`** (переменная `busy` уже вычислена строкой выше), иначе оставить `b` планировщика;
4. тем же `pf_cap` ограничивать `Worker::set_pp_lend(...)` / `vram_lend(...)` на время чтения — это их `lend()`, и именно он дал 3.75–5.17×;
5. завести счётчик «decode-шаг, задевший host-backed эксперта» (аналог их «VRAM hits %»: у нас есть `ec_live_pub_`/`ec_cap_pub_`, `vram_stat(0..5)`) — без него эффект нечем приписать.

Гейт: paced **и** burst, 3 повтора, рандомизированный порядок, как в `docs/PF-TIMER.md` §5. Принять, если burst p50 ≤ off (сейчас +4.58 %) **и** p95 ≤ off × 0.95 **и** tasks/h ≥ 0.98×. Убить, если p95 ≥ off: значит стойло определяется переливанием экспертов, а не границей волны.

### P2 (после P1, отдельно): CoW для пинов на 2 MiB VMM-грануле

У нас уже есть `cuMemAddressReserve` + `cuMemMap` (`src/flash/flash.cu:1176-1187, 4093-4105`) и непрерывный регион KV на слот — **page table не нужен**: физическую подкладку можно менять под тем же VA. Схема:

* пин хранится как набор 2 MiB VMM-чанков, `refcount` на чанк; новая сессия с тем же префиксом мапит те же чанки в свой регион (0 копий, 0 дублей VRAM);
* CoW — только на частичный хвостовой чанк: D2D ≤ 2 MiB × n_qsa_layers (≤ 46 MiB на 23 слоя), не per-token;
* гранула 2 MiB ≈ 481 страница ≈ 1 924 ячейки int8 — грубее их 4 ячеек, но для префикса достаточно.

Арифметика, которую это убирает: пин на 0.5 GB (`FLASH_PREFIX_GB=0.5`) при попадании — H2D всего префикса, ~40 ms по PCIe 4.0 x16 (~12 GB/s); при CoW — H2D только таблицы (128K токенов = 128 KB, ~10 µs) + копии на дивергенции. Их `STRATA_PREFIX_AUTO_CKPT` показывает, что авточекпоинт каждые ≥4096 токенов — рабочая политика для таких гранул.

### P3 (дешёвый промежуточный шаг)

Держать пин не в host-пуле (`hpool`), а в отдельной **VRAM-арене** и восстанавливать D2D: для 0.5 GB это ~0.6 ms вместо ~40 ms. Не требует page table и инвариантен к нашим регионам; цена — VRAM (бюджет `FLASH_PREFIX_GB` переезжает в VRAM).

## 7. Что не проверено / риск

* Все числа Strata — их стенд (RTX 5090 sm_120, CUDA 13.0, `--batch 4`); на 2×3090 sm_86 ни ITL-бюджет, ни CoW не мерились.
* CoW у них требует `STRATA_SHARED_KV_POOL=1`; их же caveat: без CoW продолжение запроса требует места на **две** копии промпта, иначе ошибка запроса вместо «успешного» однотокенного ответа.
* P1 меняет нарезку промпта на батчи ⇒ паритет текста 4/4 обязателен (`bench/w64/parity.py`), как в `PF-TIMER.md`.
* P2/P3 не трогают арифметику KV, но P2 меняет владение памятью — паритет по тексту плюс `FLASH_EC_VERIFY=1` на прогоне.

## 8. Ссылки

* PR #9141: https://github.com/Niko1221/Strata/pull/9141 · #9041 · #9082 · #9057 · #4224
* `engine/include/strata/core/shared_kv_pool.hpp`, `shared_kv_plan.hpp`, `engine/src/core/shared_kv_pool.cpp`, `engine/include/strata/program/batch_read.hpp`, `engine/src/program/generate.cpp` (head `a498c31e6c`)
* Green Contexts (CC 9.0, CUDA 12.4+): https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html
