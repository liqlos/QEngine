# REVIEW-PERF-DEFAULT — какая работа добавлена на дефолтном пути

Дата: 2026-12-14. Дерево `/home/aleksei/Projects/homelab/ai/qengine`, HEAD `4d21ec6`, база `68e7021` (merge upstream 2.3.0).
Вопрос ревью: текст на дефолте побайтово тот же (`docs/W64.md` §10.1, guard3 PART 1), но делает ли дефолтный путь
ту же РАБОТУ, что и база. Метод: прочитан весь diff `68e7021..HEAD -- src/`, для каждого изменения прослежено,
исполняется ли оно при пустом окружении; ключевые факты о дефолте (сплит PP, TAPL, `gmin`, границы capture)
проверены по коду. Все оценки — расчётные, не измерения: run-доступа (docker/GPU) у ревью не было.

**TL;DR.** На стенде 23/17 (rows=3, флаги off) diff добавляет ≈0.5–1.5 µs на шаг — 0.004–0.012 % от 11.98 мс:
мерить нечего. Единственная статья дороже 5 µs — сбор тейпов драфтера (`flash_batch.cuh:698`, 10–20 µs/шаг),
и она включается только там, где драфтер загружен (20/20 или TP) и при флагах off не используется вообще.

## 0. Что считается дефолтным путём

Дефолт = env из `bench/w64/regress.sh` — им же снят гейт «текст не изменился»: `FLASH_PAR=pp`,
`FLASH_PP_LAYERS=23,17`, `FLASH_MAX_SEQS=4`, `FLASH_BATCH_K1_N=0`, `FLASH_MTP_K=2`, `--mtp-k 2`,
никаких feature-флагов, c=1. Стенд: 2×RTX 3090 (sm_86), `docs/BENCH.md` §1. Чётный сплит 20/20 — тоже
штатная конфигурация стенда (`BENCH.md` §2.3, армы `o_2020_*`, разница шага <0.5 %), поэтому разобран и он.

Факты, на которых держится разбор (с путями):

* `rows = k + 1 = 3`, шаг `10.71 + 0.424·3 = 11.98 мс`, фикс 5.57 мс (`BENCH.md` §4; там же c=1-шаг 9.38 мс
  для `l2_off` — порядок величины тот же).
* **Драфтер DFlash2 на 23/17 не загружается**: грузится он только если найден чекпойнт (`flash.cu:2042` `mst`,
  авто-поиск `<model dir>/dflash2/model.safetensors` — `flash.cu:2046-2054`) и `flash_dfl.cuh:846`
  `taps_local = p_.l0 <= TAPL[0]` (=20); у последней ступени 23/17 `p_.l0 = 23` → `dfl_ == nullptr`. На 20/20
  `p_.l0 = 20` → драфтер загружается (если чекпойнт на месте) и вся [w64-dflpp]/[dfl-batch] работа
  становится дефолтной; в TP — тем более.
* Lookup off (`FLASH_PP_LOOKUP` default 0) → `blk_ == false`, `rows = k+1`.
* `m = 3 < FLASH_MOE_G = 9` → MoE идёт негрупповым путём (`k_moe_gu<1>`, `k_moe_dn<1,false,false>`);
  `k_moe_dn_g` (dynamic smem, 32 KiB) на rows=3 не запускается.
* Граф: `batch_launch` захватывает `batch_body` (`flash_batch.cuh:1012-1014`). Host-код слоёв (`trunk_b`,
  `qsa_b`, `moe`) исполняется на capture один раз на форму; в реплей идут только узлы. Поэтому per-step
  работа = только код вне `batch_body` (плюс сами узлы графа).

## 1. Таблица A — что добавляется на самом дефолтном стенде (23/17, c=1, rows=3)

Ранжировано по стоимости. % — от 11.98 мс.

| # | место | что именно | почему на дефолте | оценка/шаг | фикс |
|---|-------|------------|-------------------|------------|------|
| A1 | `src/flash/flash_batch.cuh:1031` | `const int dfl_ppv = env_int("FLASH_DFLASH_PP", 0);` — `getenv`+`strtol` на КАЖДЫЙ `batch_launch` | переменная не `static`, исполняется до проверки `dfl_` | 0.3–1.0 µs (0.003–0.008 %) | `static const int dfl_ppv = ...` |
| A2 | `flash_batch.cuh:767, 1086-1088, 889` | MAXM 32→64: `bseg_h_` H2D 776→1544 B, `spec_state_get` 4.2→8.3 KB, `svt_bk_` | MAXM — константа вне флагов | 0.1–0.5 µs (копии latency-bound) | — |
| A3 | `src/flash/flash_capi.cpp:8346-8347, 8446, 8478, 8636` | `[lkdrop]`-счётчики `g_lkst.d_*++` в `brows()`/`brows_fit()`/двух `fits_now` | безусловный учёт для lookup-статистики, хотя lookup off | 0.03–0.05 µs (3–6 RMW) | гейт по `FLASH_LK_STATS` |
| A4 | `flash_capi.cpp:8218` | `CHECK(toks[j].size() <= kMaxStepOut)` на слот | безусловный CHECK | <0.01 µs | — |
| A5 | `flash_batch.cuh:773` | `k_bmeta<<<1, MAXM>>>` — 64 потока вместо 32, 1 блок | MAXM | 0–0.05 µs | — |
| A6 | `flash_batch.cuh:335` | clamp `a` в `k_accept_b` (+2 инструкции на строку) | `kMaxStepOut` | <0.01 µs | — |
| A7 | `flash.cu:6865/6867`, `flash_kernels.cuh:1930` | IDX_TAIL 32→128: `memset` кольца 4×, prefill-цикл пишет 128 строк вместо 32 | константа вне флагов | prefill only: ~2 µs на чанк 2048; +≈2 MB VRAM/карта | размер от `4+MAXP` (68→128) |
| A8 | `flash_batch.cuh:810-814, 1052, 1237-1243` | null-check `dfl_` в `batch_launch`/`batch_finish`/`batch_body` | `dfl_ == nullptr` | <0.01 µs | — |
| A9 | `flash.cu:488/500` из `flash_batch.cuh:639/642` | `batch_invariant()` 2× на слой | вызов без флага | 0/шаг: capture-time, в реплей не входит | — |
| **итого** | | | | **≈0.5–1.5 µs/шаг = 0.004–0.012 %** | |

То есть на стенде 23/17 добавка на два порядка ниже MDE (`BENCH.md` §2: MDE единицы процентов).

## 2. Таблица B — та же работа в конфигурациях, которые дефолт тоже обслуживает

Ранжировано по стоимости. B1–B3 включаются ровно тогда, когда драфтер загружен: чекпойнт найден И сплит
чётный 20/20 (`p_.l0 = 20 <= TAPL[0]`) или TP. B4 — любой c≥2; B5 — m≥9 (группа из 3+ слотов, c≈7–8).

| # | место | что именно | условие | оценка | фикс |
|---|-------|------------|----------|--------|------|
| B1 | `flash_batch.cuh:698` (`trunk_b`) | `if (dfl_) dfl_tap(li, m, 0, m);` — до 5 узлов `k_tap_pos` на шаг (все `TAPL`) | драфтер загружен; при `FLASH_DFLASH_PP=0`/`_BATCH=0` шаг пишет `[dflpp-gate] skip` и драфтит MTP — тейпы не читает никто | **10–20 µs/шаг (0.08–0.17 %)** | гейт `dfl_->step_on` (см. фикс 1) |
| B2 | `flash.cu:9565, 11885` | `dfl_prefill_end` теперь зовётся и под PP (было `!p_.pp()`): полный ctx-пасс драфтера на `min(n, 2048)` строк ≈96 запусков на промпт | драфтер загружен; при флагах off кольцо никто не читает | **1–3 мс на промпт** (TTFT) | тот же гейт `step_on` |
| B3 | `flash_dfl.cuh:846`, `flash.cu:2042` | драфтер грузится под PP: ≈0.3–0.4 ГБ VRAM последней ступени (`d->bytes`) + 2 кодовые книги `VOCAB×256×2` в pinned host (≈254 МБ) | чекпойнт найден + taps-local split | ёмкость: минус ~0.4 ГБ KV-пула / экспертного кеша | не грузить без `FLASH_DFLASH_PP`/`_BATCH` |
| B4 | `flash_pp.cpp:1187-1225` | EVROWS **включён по умолчанию** (`env_int("FLASH_PPB_EVROWS", 1)`, `FLAGS.md:92`): 2 `vector` + 2 `assign` + 2 `vector` внутри `lkb::alloc_rows` на группу за шаг | c≥2 (на стенде 4 слота / 3 группы → есть группы по 2) | **1–3 µs/шаг** (6 аллокаций) | пропуск, если нет широких планов + буферы в `BgGroup` |
| B5 | `flash_kernels.cuh:6963, 6974` + `flash.cu:8558, 8595` | `k_moe_dn_g`: dynamic smem 8·MAXM·16 = 32 KiB (float) вместо 16 KiB static; обнуление `for (i < 8*MAXM*16)` при m=9 — 7× лишнего | m≥9 (группа 3+ слота, c≈7–8) | **2–4 µs/шаг** (обнуление; occupancy не страдает: 128 блоков на 82 SM) | обнулять `8*m*16`, а не `8*MAXM*16` |
| B6 | `flash.cu:8516` | router K-split выключен при m>32 (`m <= 32`), 33..64 идут plain `gemv_w8` | только широкие lookup-шаги | шире 32 строк — отдельная регрессия, к rows=3 не относится | — |
| B7 | `flash.cu:7084, 7096-7097` | `FLASH_HC_DEC_MAX` default = MAXM = 64: при 33..64 строках дефолт молча уходит на decode-HC split-путь (другая арифметика) | m=33..64 | только широкие шаги; `W64.md` §7 п.5 — вернуть 32 | — |
| B8 | `flash.h:2482`, `flash.cu:12552-12557`, `flash_kernels.cuh:7278, 7307, 7340` | lookup: `kLkWords` 32→65 (allgather 128→260 B/шаг), `k_lk_scan` до 64 вместо 32, `k_lk_agree` 32→128 потоков | lookup on (PP: `FLASH_PP_LOOKUP=1`; TP: `FLASH_BLK_HI=12` — по умолчанию) | lookup-only, к дефолту PP не относится | — |
| B9 | `flash_dfl.cuh:1203, 1609` | `env_int("FLASH_DFLASH_DEBUG")` в `dfl_ctx()`/`dfl_next()`/`dfl_batch()` без кеша | драфтер загружен | 0/шаг в графе; при `FLASH_GRAPH=0` — 1–2 мкс/шаг | `static const bool` |
| B10 | `flash_batch.cuh:813, 975` | логи `[dflpp-gate]`/`[dflbatch-gate]` не за `FLASH_DFLASH_DEBUG` | драфтер / `FLASH_DFLASH_BATCH` | 8 строк один раз (capture-time) | под debug-флаг |

Итог по таблице B: **единственная статья дороже 5 µs — B1 (10–20 µs/шаг)**, и она существует только в
taps-local конфигурации, где при флагах off драфтер не используется вообще (мёртвая работа).
На стенде 23/17 её нет.

## 3. CUDA-graph capture: не сломано ли при флагах off

Захватывается ровно `batch_body` (`flash_batch.cuh:1012-1014`: `BeginCapture` → `batch_body` → `EndCapture`);
для одиночного пути — `body()` (`flash.cu:12373-12376`, `12662-12664`).

* **При флагах off нового кода в захватываемой области нет**: только null-check `dfl_` и два
  `static const bool env_int` (инициализируются один раз); если `dfl_` загружен — ещё `static int g` и до 8
  строк `[dflpp-gate]` (B10), это host-I/O на capture, не ломает. Ни `cudaMalloc`, ни `std::vector`, ни sync,
  ни D2H внутри нет — capture безопасен, молчаливого разрыва не будет.
* `std::vector`-кандидаты из diff лежат ВНЕ capture: `dfl_->bn_kd.assign(nseg, 0)` (`flash_batch.cuh:963`) —
  в `batch_launch` до `BeginCapture`; `lkb::alloc_rows`/EVROWS — в `bg_task`; `brows_fit` — в планировщике.
* Единственное место, где новый `std::vector` + `cudaMemcpy` D2H действительно попадают в captured region:
  `Worker::dfl_dbg` (`flash_dfl.cuh:1229-1242`, `std::vector<unsigned char> b(nb)` и синхронные D2H) и
  debug-блок `dfl_batch` (`flash_dfl.cuh:1589-1600`, `cudaMemcpy` внутри), плюс сборка `std::string`
  (`1562-1571`). Это требует `FLASH_DFLASH_PP=1` (блок внутри графа) **и** `FLASH_DFLASH_DEBUG=1`; при
  DEBUG=0 — no-op. `dfl_dbg` возвращается по ошибке копии, но оставляет sticky-ошибку, которую подхватит
  следующий `CUDA_CHECK` шага — то есть ошибка громкая, не тихая. В дефолт не входит; для `_BATCH=1`
  путь с `bn_step` специально не делает device-read (комментарий `flash_dfl.cuh:1560-1561`), так что там
  только host-аллокация `std::string` внутри capture.

## 4. Три фикса первыми

1. **Не собирать тейпы драфтера, если шаг не будет драфтить** (`flash_batch.cuh:698`, `flash.cu:9565/11885`).
   Считать в `batch_launch` (до capture, рядом с `bn_step`) `dfl_->step_on = bd || (FLASH_DFLASH_PP==1 && nseg==1 && k>0 && m>1)`
   и ставить `if (dfl_ && dfl_->step_on) dfl_tap(li, m, 0, m);`; `dfl_prefill_end` звать только при `step_on`.
   Экономия: 10–20 µs/шаг + 1–3 мс/промпт во всех taps-local конфигурациях; на 23/17 — 0 (там и так 0).
2. **EVROWS не должен платить, когда платить не за что** (`flash_pp.cpp:1187`). Одна строка перед блоком:
   `bool wide = false; for (int x : g.cur) wide |= bs_[x].rows > bk_ + 1;` и `if (evrows && g.cur.size() > 1 && wide)`,
   плюс `mt`/`vl` сделать членами `BgGroup` (resize вместо аллокаций), буферы `alloc_rows` — передавать снаружи.
   Экономия: 1–3 µs/шаг и 6 аллокаций/шаг на каждом c≥2, то есть в продовом режиме (при lookup off план
   всё равно не меняется — это чистая цена).
3. **Убрать `getenv` из шага и спрятать gate-лог** (`flash_batch.cuh:1031`, `813`): `static const int dfl_ppv`
   и `if (env_int("FLASH_DFLASH_DEBUG", 0) && dfl_ && ...)` вокруг `[dflpp-gate]`. Это единственный
   не-`static` `env_int` на дефолтном шаге и единственный лог не за stats/debug-флагом.

Четвёртым, тем же классом (если делать): обнуление `k_moe_dn_g` по `m`, а не по `MAXM` (B5, 2–4 µs/шаг при m≥9).

## 5. Проверено и чисто (чтобы не искать снова)

* Новых kernel launch на стенде 23/17 нет: diff добавляет запуски только под `dfl_` (B1/B2), lookup (B8),
  conf-head (`k_argmax_conf_final`) и grouped MoE при m≥9 (B5).
* Новых host↔device sync в дефолтном пути нет; новый `cudaStreamSynchronize` — только под
  `FLASH_DFLASH_PP>=2` (`flash_batch.cuh:1043`).
* Смены шаблонного варианта при m≤8 нет: `NT_LAUNCH` даёт `KERNEL<1>`, `k_moe_dn<1,false,false>`,
  `k_qsa_dec<kv1>` с прежним `kv1_dec(3)`, `qd_mint(3)` — те же, т.к. `batch_invariant()` false.
* `k_moe_dn_g` dynamic smem occupancy не роняет: сетка `H/16 = 128` блоков на 82 SM (1.6 блока/SM при
  лимите 3 по 32 KiB) — эффект только в обнулении (B5).
* `kMaxSlots` остался 32 (был `MAXM`=32) — циклы по слотам не выросли; рост `MAXM` виден только в копиях A2.
* `last_print`/`[lkstats]` — за `FLASH_LK_STATS`; `lkstats_maybe_log` в `ppb_step` — ещё и за `FLASH_PP_LOOKUP`.

## 6. Стоит ли мерить

* **На дефолтном стенде (23/17, c=1): нет.** 0.5–1.5 µs на 11.98 мс — 0.01 %; MDE по `BENCH.md` §2 —
  единицы процентов, такой эффект не виден и не важен.
* Мерить имеет смысл только если прод пойдёт на taps-local split (20/20 — штатный арм стенда): тогда
  B1 = 0.08–0.17 % на шаг, B2 = 1–3 мс TTFT и −0.4 ГБ KV-пула. И то это ловится не A/B по tok/s, а
  `nsys --stats`: число CUDA-узлов на шаг (ожидаемо +5 при загруженном драфтере, +0 без него).
* Если всё же A/B по времени шага — только при оценке ≥1 % и по протоколу `BENCH.md` §2 (n≈12 на арм).
