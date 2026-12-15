# REVIEW-FLAGS-B — безопасность фича-флагов: speculative/drafter + prefill-round

Ревьюер: независимый субагент `flag-review-b`. Дата: 2026-12-14. Дерево: `/home/aleksei/Projects/homelab/ai/qengine`,
HEAD `b39ac33` (`feat/w64-pp`) **плюс незакоммиченные правки** (`git status`: `M server/app.py`,
`M src/flash/flash_pp.cpp`, `M src/flash/flash_dfl.cuh`, `M src/flash/flash_batch.cuh`).
Метод: только чтение кода и диффов (`git diff HEAD~20..HEAD`, `git diff` рабочего дерева);
сборок, запусков, docker и GPU-заданий не было (запрещено брифом). Всё, что ниже, — вывод из кода,
номера строк по текущему (грязному) дереву.

Проверялись: `FLASH_MTP_*`, `FLASH_DFLASH*` (`PP`, `DEBUG`, `BATCH`, `B`, `PTAP`), калибровочные гейты
драфтера (`FLASH_DFLASH_CAL/COSTS/MTPCOST/CALDUMP`, `Q_*`/`cold`-гейты колец), `FLASH_LK_*`, `FLASH_PP_GROUPS`,
`FLASH_PPB_*` (`PROF`, `MB_BUSY/MB_MIN`, `EVROWS/EVCEIL`, `GROUPS`, `AHEAD`, `ROUNDS*`, `PERSIST`, `DSHARE`),
`FLASH_PF_ROUND/PASS_ROWS/ROUNDS`, `QE_DEC_GEMM`, `FLASH_ATTN_DEC/DEC_INV/ELC/FZAR`.

**Отдельно: пяти имён из брифа в дереве нет** (проверено грепом по `src/ server/ tests/`):
`FLASH_DRF*` (0 попаданий), `FLASH_PP_GROUPS` (реальное имя — `FLASH_PPB_GROUPS`),
`FLASH_ATTN_DEC_INV` (реальное — `FLASH_DEC_INV`), `FLASH_ATTN_ELC` (реальное — `FLASH_ELC`),
`FLASH_ATTN_FZAR` (реальное — `FLASH_FZAR`). Любая такая строка окружения читается только по точному имени,
поэтому оператор, выставивший имя из брифа, получает **полное молчание** — не ошибку, не строку в логе.
«Калибровочные/прогревочные гейты» драфтера (то, что бриф назвал `FLASH_DRF*`) в дереве живут как
`FLASH_DFLASH_CAL|COSTS|MTPCOST|CALDUMP` (`flash_dfl.cuh:1129-1150,1317`), `Q_*`-таблица `FLASH_DFLASH_KFIX`
(`:1123`) и `cold`-гейты per-slot колец (`k_dfl_slot_inval`, `d.slh[s].cold` — в диффе рабочего дерева по `flash_dfl.cuh`).

---

## 1. БЛОКЕР

### Б-1. «Флаг OFF = старый путь» невыполнимо: `FLASH_PPB_EVROWS` в рабочем дереве включён по умолчанию

`src/flash/flash_pp.cpp:1184-1190` (незакоммичено; в HEAD `647d63d` было `env_int("FLASH_PPB_EVROWS", 0)`):

```cpp
        // [w64] on by default since the confirmed measurement: +22.6 % aggregate at 4 slots (Welch t=105,
        // CI [159.7, 174.8] tok/s, parity 4/4, stdev 1.0) against the equal fair share; an n == 1 group is skipped anyway
        static const bool evrows = env_int("FLASH_PPB_EVROWS", 1) != 0;
```

Это единственный дефолт, перевёрнутый «пока добавляли флаг», и он перевёрнут **в ветке, где сам бриф требует
обратного**. Расхождения с документами того же дерева:

* `docs/PLAN-STATUS.md:27` — «`lkb::alloc_rows` + `FLASH_PPB_EVROWS` готовы и юнит-тестированы, **не измерены**»;
* `docs/PLAN-STATUS.md:70` — «A/B запущен и ждёт в очереди»;
* `docs/REVIEW-W64-ROUND2.md:254` — «`FLASH_PPB_EVROWS` / `FLASH_PPB_EVCEIL` | живые, дефолт 0»;
* `docs/advanced.md` не содержит `FLASH_PPB_EVROWS` вообще (греп по `docs/*.md`: только `PLAN-STATUS`, `REFS`,
  `REVIEW-W64-ROUND2`), т.е. выключить его по документации нельзя — ручки в справочнике нет.

Почему это блокер, а не «просто дефолт»: ON-путь меняет **число строк на сегмент внутри одного запуска**
(`lkb::alloc_rows`, `src/lk_budget.h:303-349`, `out[i] ∈ [kb+1, 1+match[i]]`), а на постоянство числа строк
завязаны как минимум четыре потребителя (см. Б-2 и Р-3). OFF-путь при этом честный (весь блок под `if (evrows`,
`:1189`), но получить его в этом образе можно только правкой окружения, которой нет ни в одном доке.

### Б-2. Драфтер под PP стартует, грузит память и **не даёт черновиков** — молча, и гарда из DEAD-ENDS нет

Три гейта, которые надо читать вместе:

1. **Загрузка** (`src/flash/flash_dfl.cuh:836`): `if (!p_.last() || (p_.pp() && !taps_local) || !hw.q)` —
   PP-последняя стадия с локальными tap-слоями грузит драфтер **независимо от `FLASH_DFLASH_PP`**. При 20/20
   сплите `taps_local` истинно (`const bool taps_local = p_.l0 <= TAPL[0];`, `:835`), т.е. на нашем PP-сплите
   драфтер грузится всегда. Строка лога `:845` при этом говорит «drafter on stage %d», а стартовая строка сервера
   (`flash_capi.cpp:4905`) — «DFlash2 drafter on (FLASH_DFLASH=1)».
2. **Шаг на последней стадии** (`src/flash/flash_batch.cuh:807-809`):
   ```cpp
   static const bool dfl_pp_on = env_int("FLASH_DFLASH_PP", 0) != 0;
   static const bool dfl_in_graph = env_int("FLASH_DFLASH_PP", 0) == 1;  // 2: the step runs after the graph
   const bool dfl_step = !bd_step && dfl_pp_on && dfl_in_graph && dfl_ && nseg == 1 && k > 0 && m > 1;
   ```
   `FLASH_DFLASH_PP` по умолчанию **0** → `dfl_step == false` на дефолтном PP-плече.
3. **Батчевый шаг** (`:948-960`): `static const bool bdenv = env_int("FLASH_DFLASH_BATCH", 0) != 0;` — тоже 0 по
   умолчанию, и даже при 1 требует `!ragged`, т.е. `rows[i] == k + 1` для **каждого** сегмента (`:953`).

Итог по умолчанию на PP (`FLASH_PAR=pp`, всё остальное дефолтное): `FLASH_DFLASH=dfl_default()` = ON
(`flash.cu:2034,2040`), драфтер загружен (0.23 ГБ VRAM/карту + 0.25 ГБ pinned host, `docs/REVIEW-DFLASH2-PP.md:191`),
`dfl_tap` снимается на каждом батчевом шаге — и **ни одного черновика**: `k_next_b` получает MTP-цепочку либо 0.
Черновиками это не считается нигде:

* грепом по `src/` нет ни одного `assert/CHECK` на «accept > 0» на прогреве — ровно того пункта (2), который
  `docs/DEAD-ENDS.md:521-524` объявляет обязательным («(2) assert «accept > 0» на прогреве, иначе сервер молча
  стартует с нулём»);
* единственные диагностические строки — `[dflpp-gate] skip %d` (`flash_batch.cuh:810-814`, `if (++g <= 8)`) и
  `[dflbatch-gate] MTP step %d` (`:966-970`, `if (++nb <= 8)`). **После восьми шагов — тишина навсегда**, хотя
  именно длинный прод-прогон и должен показать деградацию приёма;
* метрика приёма (`[lkstats] drafts_accepted/offered`) считает только lookup-шаги (`flash_capi.cpp:8099-8109`),
  т.е. при выключенном lookup нулевой приём драфтера не виден и там.

Класс отказа — точно тот, что в архиве (`P3`, `docs/DEAD-ENDS.md:505-524`: «the server starts without an error and
almost every draft is rejected»), и наш собственный чек-лист из него **не реализован**. Комбинация, при которой
это дефолт: `FLASH_PAR=pp` + `c >= 1` (полный список в §5, п.2).

---

## 2. Риски

### Р-1. `FLASH_DFLASH_BATCH=1` и lookup взаимоисключающи, а по умолчанию включены оба

`src/flash/flash_batch.cuh:819`:
```cpp
    if (blk_ && k > 0 && !dfl_step && !bd_step) {  // lookup drafts replace the MTP drafts of segments whose history repeats
```
Драфтер «владеет» шагом: на шаге, который он обслуживает, lookup-ядра не запускаются вовсе. Дальше — арифметика
взаимной достижимости на нашем же дефолтном профиле:

* `blk_` по умолчанию **включён** (`flash_seq.cu:338`: `blk_ = env_int("FLASH_BATCH_LOOKUP", 1) && (!p_.pp() || env_int("FLASH_PP_LOOKUP", 0));`),
* `blk_hi_ = 12`, `blk_lmax_ = 8` на `QE_Q35` (`flash_seq.cu:345,348`),
* `bd` требует `!ragged`, т.е. **ни одного** сегмента с `rows > k+1`. Как только lookup находит совпадение
  ≥ `FLASH_BLK_HI` хотя бы у одного слота батча, `rows` этого сегмента = `1+lim > k+1` → `ragged = true`
  (`:868`, `ragged |= r != k + 1;`) → `bd_why = "ragged rows (uniform k + 1 rows per segment only)"` → шаг целиком
  уходит в MTP, и заодно **обнуляются кольца per-slot драфтера** (`:975-980`).

На агентской/копирующей нагрузке (та самая, под которую весь w64-кампания) lookup срабатывает почти на каждом
шаге — значит `FLASH_DFLASH_BATCH=1` на практике почти всегда спит. Обратная сторона: когда `bd` всё-таки
срабатывает, он молча гасит `FLASH_PP_LOOKUP`, `FLASH_LK_*` и `FLASH_PPB_EVROWS` на этих шагах.
Пересечение с Б-1: с `FLASH_PPB_EVROWS=1` (дефолт) `ragged` делается **ещё и** раскидыванием строк по ценности
(`b.rows` пересчитывается в `bg_task`, `:1189-1231`), т.е. вероятность `bd` падает до нуля даже без lookup-совпадений.

### Р-2. Шаг может нести больше 64 токенов на слот: инвариант теперь держит клэмп, а не план

Страйд приёмки — 64 int на слот (`constexpr int kMaxStepOut = 64;`, `flash.h:174`). Обещание «строки x ahead ≤ 64»
считается от **простого** шага, а не от плана:
```cpp
const int ahmax = std::max(1, std::min(AH, 64 / (kb + 1) - 1));   // flash_capi.cpp:8025
if (!q.noahead && need <= e->ctx && e->ensure_region(...)) rmax[j] = std::min(R, 64 / (kb + 1));  // :8124
```
При `kb = 2`, `ahmax = 4` и плане 17 строк (17 x 4 = 68 > 64) или `FLASH_BLK_LMAX=16` (те самые измерительные
плечи: `bench/w64/conc.sh` ходит с `FLASH_BLK_LMAX=16`) шаг выносит больше 64 токенов. Старый баг (Б-1 в
`docs/REVIEW-W64-ROUND2.md`) **закрыт** клэмпом и очередью (`flash_capi.cpp:856-864`:
`const int ntake = ... kMaxStepOut; ... q.ppb_out.insert(...)`), т.е. порчи чужого слота больше нет. Но цена:

* «один вызов = один шаг» больше не верно — лишние токены возвращаются следующим вызовом через ветку
  `if (!q.ppb_out.empty()) { ... continue; }` (`:8084-8088`), где `bg_take` **не вызывается**;
* `park` в движке считается от плана вызывающего, а не от пересчитанных строк (`flash_pp.cpp:1039`:
  `b.park = (int)b.steps.size() >= b.ahead || (int)b.toks.size() + std::max(k + 1, b.rows) > 64;`), поэтому
  парковка опаздывает ровно на разницу `evrows`-плана и `b.rows`; клэмп её догоняет, но `itl_add`
  (`server/app.py:3455`) получает искажённый гэп;
* с `FLASH_PF_ROUND=1` этот искажённый гэп — единственный вход `rounds_now()` (`app.py:1540-1555`), т.е. R
  подстраивается под метрику, в которую попали «догоняющие» вызовы без шага.

### Р-3. `FLASH_LK_EMA` (и `FLASH_LK_COST`) на TP-пути не получают мотива — политика вырождается в константу

`q.blk_acc` пишется **только** в конвейерных путях:
```cpp
q.blk_acc = m - 1;   // flash_capi.cpp:839 (ppb_apply)
q.blk_acc = m - 1;   // flash_capi.cpp:8186 (ppb_step)
```
TP-путь (`qe_step_batch`) выставляет рядом только `q.blk_last`/`q.blk_full` (`:8302-8303`) — `blk_acc` там **нет**.
А от него зависят уже две политики:
```cpp
if (mq.cuse >= 0 && q.blk_acc > 0) { ... }          // :8373  FLASH_LK_COST
mq.eacc = q.blk_acc + 1;                             // :8397  FLASH_LK_EMA  (всегда 1 на TP)
```
Следствие: `FLASH_LK_COST=1` на TP залипает на первой кандидатуре (8) — это Р-3 из прошлого ревью, **не исправлено**;
`FLASH_LK_EMA=1` на TP получает `accept_len = 1` всегда, `ema_width` (`lk_budget.h:135-160`) возвращает нижнюю
границу, и флаг молча превращается в «фиксированный `FLASH_LK_WMIN2`» (дефолт 16). Т.е. `FLASH_LK_EMA`, `FLASH_LK_WMIN2`
и `FLASH_LK_WMAX` на TP — не адаптивная ширина, а константа, и в логе это никак не отличить от «политика решила 16».

### Р-4. `FLASH_PF_ROUND=1` в режиме B: чанк сервера и реальный пасс движка расходятся

Сервер берёт размер пасса один раз, из C-API:
```python
f = getattr(gen.engine, "prefill_chunk", None)   # server/app.py:1342
self.pass_rows = max(PFM_ROWS, int(f()) if f is not None else 0)   # :1343
a.prefill_chunk = self.pass_rows                     # :1425
```
```cpp
if (e->ppb) return std::max(PFM, std::min(pass, env_int("FLASH_PPB_MB_BUSY", pass)));   // flash_capi.cpp:7255
```
А фактический пасс режется ещё и `srv_cap` региона:
```cpp
const int cap = pp.srv_cap(j->base, pf.n);
b = std::max(PFM, std::min(b, cap - PFM) / PFM * PFM);      // flash_capi.cpp:4115-4116
```
Если у слота большой закэшированный контекст, `cap` много меньше 16384 → один «пасс» сервера = N пассов движка,
и после каждого из них сервер делает R раундов декода. Тогда: `join_cap()` (`app.py:1526-1527`,
`return self.pass_rows + 512`) впускает в один «пасс» до 16896 строк промптов, а ITL-гард считает, что стойл
в 8 раз меньше. `FLASH_PF_PASS_ROWS` при этом не валидируется ни на `srv_cap`, ни на кратность `PFM` (512):
`T = std::min(budget, B - PFM)` (`:7301`) молча режет до целых PFM-кусков, а сервер печатает исходное число
(`app.py:1346-1348`) — в логе «пасс 3000», на деле 2560.

### Р-5. `FLASH_PF_ROUND=1` + несколько промптов: `srv_wait_next` ждёт **любой** пасс, не свой

```cpp
if (last) { fmb_++; fcv_.notify_all(); }   // flash_pp.cpp:788  — счётчик глобальный
bool PpEngine::srv_wait_next(double ms) { ... const long long n = fmb_ + 1; ... }   // :816-827
```
При `FLASH_PF_MULTI=1` (дефолт) в очереди стадий живут до 8 промптов (`MULTI_MAX = 8`), и `ppb_more`
(`flash_capi.cpp:4255-4265`) вернёт 0 после пасса **чужого** задания, а `qe_prefill_multi_caps` для режима B
опрашивает только `slots[0]` (`:7281-7286`). Контракт «один пасс → R раундов» превращается в «какой-то пасс →
R раундов»: лишние стойла и лишние вызовы. Не порча данных, но ровно та метрика (ITL p95), ради которой флаг и
вводился, измеряется не на том событии.

### Р-6. `FLASH_DFLASH_DEBUG=1` делает синхронный D2H внутри захватываемого графа

```cpp
if (env_int("FLASH_DFLASH_DEBUG", 0)) {
    static int nctx = 0;
    if (++nctx <= 4) {
        int p0 = -1;
        CUDA_CHECK(cudaMemcpy(&p0, pos, 4, cudaMemcpyDeviceToHost));   // flash_dfl.cuh:1196
```
`dfl_ctx` вызывается из `dfl_batch` (`flash_batch.cuh:815-816`), а тот — из `batch_body`, т.е. **внутри захвата**;
гейт `<= 4` гарантирует, что попадут именно первые (захватываемые) вызовы. То же в `dfl_dbg` (`:1220-1244`, 4-6
`cudaMemcpy` D2H). Это З-7 прошлого ревью — **не исправлено**. DEBUG-флаг, но отказ не «лишний лог», а
`cudaErrorStreamCaptureUnsupported` на шаге.

---

## 3. Замечания

### З-1. Дефолты, которые поехали вместе с `MAXM` (32 → 64), а не с флагом
* `src/flash/flash.cu:7082`: `static const int hc_dec_max = env_int("FLASH_HC_DEC_MAX", MAXM);` — дефолт `MAXM`
  теперь пускает 33..64 строки в split-путь `k_hcd_s`, который до ветки на этих `m` не запускался (Р-2 прошлого
  ревью, не исправлено: рекомендация была `32`).
* `src/flash/flash.cu:504`: `static const int g_rows_min = batch_invariant() ? MAXM + 1 : env_int("FLASH_ROWS_GEMV", MAXM + 1);`
  — порог row-GEMM уехал 33 → 65, т.е. хвост промпта 33..64 строки сменил ядро (Р-6 прошлого ревью, не исправлено).
* `src/model.h:790`: `static const int v = env_int("QE_DEC_GEMM", 33);` — порог не менялся, но теперь лежит **внутри**
  `[1, MAXM]`, и `dec_gemm_rows(m)` включается (`:792`) на штатных широких строках; с `FLASH_PPB_EVROWS=1` строки
  32+ — норма, а не край. Порядок fp32-суммирования внутри шага меняется от числа строк.

### З-2. `FLASH_MTP_CONF` мёртв под PP — и это известно только в MASTER
`src/flash/flash.cu:3712,3714`: `conf_on_ = env_int("FLASH_MTP_CONF", ...) && !p_.pp();` — под PP флаг читается и
выбрасывается (на `QE_Q35` его дефолт вообще 0). `docs/MASTER.md:49-50` это фиксирует, в `docs/advanced.md` — нет.

### З-3. `FLASH_DFLASH_PP` по-прежнему читается `getenv` на каждом батчевом шаге
`src/flash/flash_batch.cuh:1025`: `const int dfl_ppv = env_int("FLASH_DFLASH_PP", 0);` — без `static`, тогда как
`:807-808` те же значения защёлкнуты `static const`. Две точки истины: `dfl_step` решает по защёлке, а путь
`dfl_ppv >= 2` (`:1027`) — по живому значению (З-6 прошлого ревью, не исправлено).

### З-4. `qe_prefill_chunk` — единственное место, где PFM-квант заверен как 512
`server/app.py:3502`: `PFM_ROWS = 512`; `flash_capi.cpp:7250-7257` возвращает `max(PFM, ...)`. C-константа `PFM`
и Python-константа `PFM_ROWS` не сверяются ничем: если они разъедутся (или сборка без `qe_prefill_chunk`), сервер
молча уходит в `PASS_BOUND_CHUNK` (`app.py:1344-1345`) — это предусмотренный фолбэк, но он не логируется
отдельной строкой «движок не сообщил пасс».

### З-5. Чекпойнты prefill под `FLASH_PF_ROUND=1` укрупняются без документа
`mbmin = env_int("FLASH_PPB_MB_MIN", pf_round ? pass_rows : 4096)` (`flash_capi.cpp:4112`) → разрез на пассы =
разрез на чекпойнты, а `snap` (на 2 картах `cold_bytes() > 10e9`, `:4127-4128`) двигает каждый чекпойнт к концу
батча (`:4147-4157`). На 32K промпте это 2 позиции возобновления вместо 8+. Ни один док этого не пишет.

### З-6. `FLASH_PPB_MB_MIN` / `MB_BUSY` / `DSHARE` перестали быть константами
`flash_capi.cpp:4112,4114`; `flash_pp.cpp:886`. При `FLASH_PF_ROUND=0` значения совпадают со старыми
(4096 / 2048 / 0.5), поэтому OFF-путь чист; но оператор, знающий по докам «2048», при включённом PF_ROUND получит
16384 и не увидит подмены (в `docs/PREFILL-SCHED.md:141-143` она описана, в `advanced.md` — нет).

---

## 4. Таблица: флаг | OFF идентичен старому пути? | с чем взаимодействует | безопасная комбинация

| флаг | OFF == old path? | interacts with | safe combination |
|---|---|---|---|
| `FLASH_MTP_K` | да (read-only, `flash_capi.cpp:4822`) | `FLASH_MTP_CONF_*`, `FLASH_PPB_AHEAD` (через `kb`) | любой, но `FLASH_PP_LOOKUP=1` требует пересчёта `ahmax` |
| `FLASH_MTP_CONF/_TAU/_CONF_KMAX/_CONF_KMIN` | да | `!p_.pp()` — под PP мертвы (`flash.cu:3712/3714`); на `QE_Q35` дефолт 0 | только `FLASH_PAR=tp` |
| `FLASH_MTP_CHAIN/_CHAIN_B` | да | `FLASH_MTP_CONF` (ветка chain) | безопасно |
| `FLASH_MTP_1ROW` | да | ничего | безопасно |
| `FLASH_DFLASH` | да (`flash.cu:2040`, `lk_on_` возвращается, `flash_dfl.cuh:2173`) | **гасит single-sequence lookup** (`flash.cu:3705`); под PP грузит драфтер без дела | `FLASH_DFLASH=0` на PP или `+ FLASH_DFLASH_PP=2` при c=1 |
| `FLASH_DFLASH_PP` | да | требует `nseg==1` → **только c=1**; `=2` выносит шаг из графа и включает host-протокол | `c=1`, `FLASH_GRAPH=1`, без `FLASH_DFLASH_BATCH` |
| `FLASH_DFLASH_BATCH` | да | требует `!ragged` → конфликтует с lookup и с `FLASH_PPB_EVROWS=1`; сам гасит lookup на шаге (`flash_batch.cuh:819`) | `FLASH_DFLASH_BATCH=1 + FLASH_BATCH_LOOKUP=0 + FLASH_PPB_EVROWS=0` |
| `FLASH_DFLASH_DEBUG` | да | sync D2H в захвате (`flash_dfl.cuh:1196`) → падение шага | только `FLASH_GRAPH=0` |
| `FLASH_DFLASH_B/_PTAP/_ADAPT/_COSTS/_CAL/_CALDUMP` | да | `_B` дефолт зависит от `_ADAPT` (8/6) — дефолт одного флага задан другим | безопасно; `_CALDUMP`/`_DEBUG` — только с `FLASH_GRAPH=0` |
| `FLASH_LK_AIMD` | да | `FLASH_LK_WMIN/_WMAX/_WDEF` живут только под ним | tp, lookup-нагрузка |
| `FLASH_LK_EMA` | да | `blk_acc` не пишется на TP → вырождается в `FLASH_LK_WMIN2` (Р-3) | tp: считать это «фикс 16»; адаптивность — только ppb |
| `FLASH_LK_COST` | да | тот же дефект мотива + `cand[0]=8` | не включать на tp |
| `FLASH_LK_WMIN/_WMAX/_WDEF` | да | инертны без `AIMD` | с `AIMD` |
| `FLASH_LK_WMIN2` | да | читается только под `EMA` | с `EMA` (ppb) |
| `FLASH_LK_STATS/_EVERY` | да | только лог; `[lkstats]` формат не изменён | безопасно |
| `FLASH_PP_GROUPS` | — | **имени нет** (реальное `FLASH_PPB_GROUPS`) | — |
| `FLASH_PPB_GROUPS` | да | `EVROWS` требует группу ≥ 2 (т.е. слотов > стадий) | `=N` (дефолт) |
| `FLASH_PPB_EVROWS` | **да по коду, нет по образу** — дефолт 1 | ломает `bd` (ragged), меняет строки/сегмент, множит формы графов | `FLASH_PPB_EVROWS=0` + `FLASH_PP_LOOKUP=1` + `FLASH_BLK_LMAX<=8` |
| `FLASH_PPB_EVCEIL` | да | только под `EVROWS` | с `EVROWS=1` |
| `FLASH_PPB_PROF` | да | только счётчики, печать в `bg_stop` (`flash_pp.cpp:1244`) | безопасно |
| `FLASH_PPB_MB_BUSY/_MB_MIN` | да (4096/2048) | дефолт подменяется при `PF_ROUND=1` | задавать явно при `PF_ROUND=1` |
| `FLASH_PPB_AHEAD` | да | задаёт `toks*ahead ≤ 64`; с широкими строками переполняет (Р-2) | `AHEAD<=2` при `rows>16` |
| `FLASH_PF_ROUND` | **да** (см. §5 п.5) | `MB_MIN/MB_BUSY/DSHARE`, чекпойнты, `turns/qa/join_cap` сервера | `PF_ROUND=0` — единственный бит-в-бит старый путь |
| `FLASH_PF_PASS_ROWS` | да (не читается при 0) | не валидируется на `PFM` и `srv_cap` | кратно 512 и ≤ `srv_cap` |
| `FLASH_PF_ROUNDS` | да (читается всегда, используется только при 1) | ITL-гард `rounds_now` | с `PF_ROUND=1` |
| `QE_DEC_GEMM` | да (`0` = off) | `MAXM=64` → порог 33 внутри диапазона (З-1) | широкие плечи: `QE_DEC_GEMM=0` |
| `FLASH_ATTN_DEC` | да | `BATCH_INVARIANT=1` требует 1 (`flash.cu:459-460`) | — |
| `FLASH_DEC_INV` | да | `BATCH_INVARIANT=1` требует 1 (`:471-472`) | — |
| `FLASH_ATTN_DEC_INV` | — | **имени нет** (реальное `FLASH_DEC_INV`) | — |
| `FLASH_ELC` | да | отказ при `BATCH_INVARIANT=1` (`:474-475`); путь `m<=8` | tp, `m<=8` |
| `FLASH_FZAR` | да | отказ при `BATCH_INVARIANT=1` (`:477-478`); `m<=8` → при c>1 молча выключен | tp, c=1 |
| `FLASH_ATTN_ELC` / `FLASH_ATTN_FZAR` | — | **имён нет** (реальные `FLASH_ELC` / `FLASH_FZAR`) | — |
| `FLASH_DRF*` | — | **имени нет**; калибровка драфтера — `FLASH_DFLASH_CAL/COSTS/MTPCOST` | — |

---

## 5. Ответы по пунктам брифа

**1. Дефолты, изменившиеся вместе с флагом.** Один настоящий переворот: `FLASH_PPB_EVROWS` 0 → 1
(`flash_pp.cpp:1186`, незакоммичено), при том что доки дерева говорят «не измерены» (`PLAN-STATUS:27,70`) и
«дефолт 0» (`REVIEW-W64-ROUND2:254`), а `advanced.md` такого флага не знает (Б-1). Плюс три дефолта, ставших
**производными** от другого флага: `FLASH_PPB_MB_MIN`, `FLASH_PPB_MB_BUSY`, `FLASH_PPB_DSHARE` (`flash_capi.cpp:4112,4114`,
`flash_pp.cpp:886`) — при `PF_ROUND=0` совпадают со старыми, при 1 подменяются молча (З-6). И три «поехавших»
вместе с `MAXM`: `FLASH_HC_DEC_MAX` (`flash.cu:7082`), `FLASH_ROWS_GEMV` (`:504`), `QE_DEC_GEMM=33` (`model.h:790`) — З-1.

**2. Худшая комбинация.** `FLASH_PAR=pp`, `FLASH_PF_ROUND=1`, `FLASH_PP_LOOKUP=1`, `FLASH_DFLASH_BATCH=1`,
`FLASH_PPB_EVROWS=1` (дефолт образа), `FLASH_BLK_LMAX=16`, `c >= 3` (слотов больше, чем стадий). Что ломается
первым, по порядку:
1. **батчевый драфтер**: `EVROWS` делает строки раскиданными по ценности → `ragged` → `bd=false` навсегда,
   DFlash2 перестаёт давать черновики, а кольца слотов обнуляются каждый шаг (`flash_batch.cuh:951-980`);
   диагностика — 8 строк `[dflbatch-gate]` за всё время жизни процесса;
2. **страйд 64**: 17 строк x `AHEAD=4` = 68 > 64 → лишние токены уходят в `ppb_out`, шаг и приёмка
   перестают быть «один вызов = один шаг» (Р-2);
3. **ITL-гард**: `rounds_now()` считает R по гистограмме гэпов, в которую попали эти догоняющие вызовы,
   плюс пасс сервера ≠ пасс движка при малом `srv_cap` (Р-4) — R уходит не туда, но молча.

**3. Флаги, меняющие число черновиков/строк, которое другой компонент считает константой.**
* страйд приёмки 64 (`kMaxStepOut`, `flash.h:174`) — под ударом `FLASH_PPB_EVROWS` и `FLASH_BLK_LMAX`; теперь
  держится клэмпом (`flash_capi.cpp:856-864`), а не планом; `ahmax`/`rmax` по-прежнему считают от `kb+1` (`:8025,8124`);
* `bd` требует `rows == k+1` у всех (`flash_batch.cuh:953`), а `dfl_batch(m-1, std::min(m-1,7), ...)` (`:815`)
  пишет максимум 7 черновиков при плане `k` до `blk_lmax_`: строки 8..k несут MTP-черновики, а лимит приёмки — `k`;
* ключ графа (`:983-984`) включает `ragged ? m : 0` и бит `bd` → `EVROWS`/`dflbatch` множат формы графов (до
  `MAXM` x `nseg`) и каждая новая форма платит захват; переключение `bd` перезахватывает шаг;
* чекпойнты prefill: `PF_ROUND` делает пасс = чекпойнт, `snap` укрупняет их до 1-2 на 32K (З-5).

**4. Флаги, чей ON достижим только при c=1 или только при c>1 (молчаливая пустышка — это ловушка).**
* только **c=1**: `FLASH_DFLASH_PP=1|2` (`nseg == 1`, `flash_batch.cuh:809`); `FLASH_FZAR`/`FLASH_ELC` (`m<=8`, т.е.
  нет широкого батча); `FLASH_LK_*` в single-sequence пути при загруженном драфтере (`lk_on_ = lk_avail_ && !dfl_`,
  `flash.cu:3705`) — там они молча мертвы, тогда как батчевый lookup (`blk_`) живёт отдельно;
* только **c>1**: `FLASH_PPB_EVROWS/EVCEIL` (нужна группа ≥ 2, т.е. слотов больше стадий, `flash_pp.cpp:1189`),
  `FLASH_PPB_GROUPS/REBALANCE/PROF`, весь `FLASH_PPB_*` (нужен `FLASH_PAR=pp` и персистентный декод),
  `FLASH_DFLASH_BATCH` (нужен `nseg ≥ 1`, но на практике ≥ 2 слота, и `!ragged`);
* мёртв **везде под PP**: `FLASH_MTP_CONF` (`&& !p_.pp()`); мёртв **при c=1**: `QE_DEC_GEMM` (нужно ≥ 33 строк);
  мёртв **без `FLASH_PP_LOOKUP=1`**: `blk_` под PP (`flash_seq.cu:338`) → и `FLASH_LK_*`, и `EVROWS`, и
  `FLASH_BLK_*`; мёртв **без `FLASH_PF_ROUND=1`**: `FLASH_PF_ROUNDS`; мёртв **на TP**: `FLASH_LK_COST`, `FLASH_LK_EMA`
  (нет `blk_acc`, Р-3); и пять имён, которых нет вовсе (`FLASH_DRF*`, `FLASH_PP_GROUPS`, `FLASH_ATTN_DEC_INV`,
  `FLASH_ATTN_ELC`, `FLASH_ATTN_FZAR`).

**5. `FLASH_PF_ROUND=0` — чист ли?** Да, планирование восстанавливается **точно**; остаются три следа, ни один
из которых не меняет решения планировщика:

а) **единственный оператор OFF-пути, который теперь исполняется** — в `PpEngine::srv_run` (`flash_pp.cpp:788`):
```cpp
if (last) { fmb_++; fcv_.notify_all(); }  // [pf-round] one micro-batch (one prefill pass) through the pipeline
```
при `PF_ROUND=0` никто на `fcv_` не ждёт, так что это счётчик + `notify_all` под уже взятым `fmu_` на каждом
micro-batch — микросекунды на пасс, поведение не меняется;

б) **новый символ в ABI** `qe_prefill_chunk` (`flash_capi.cpp:7250-7257`, `qe_capi.h:93`, `engine.py:62,444-446`):
при `pf_round == false` сервер его не вызывает (`app.py:1341-1342` под `if self.pf_round`); если `.so` старее
`app.py` — `getattr(..., None)` даёт фолбэк на `PASS_BOUND_CHUNK` (`:1344-1345`). Безопасно в обе стороны;

в) **производные дефолты** `FLASH_PPB_MB_MIN / MB_BUSY / DSHARE` — при `PF_ROUND=0` равны прежним
4096 / 2048 / 0.5 (`flash_capi.cpp:4112,4114`, `flash_pp.cpp:886`), т.е. OFF-путь идентичен и здесь.

Все серверные ветки, отличающие 0 от 1, стоят за `if self.pf_round` / `or env_int("FLASH_PF_ROUND", 0) != 0` /
`and not self.pf_round` (`app.py:1336,1383,1423,1526,3232,3276,3355`), а `rounds_now`/`itl_add` вызываются только
под ними (`:3277,3455`). **Качество текста не меняется ни в одном выражении** — это и обещает
`docs/PREFILL-SCHED.md:22-24`; единственное, что PF_ROUND трогает в арифметике, — размер пасса, а он ограничен
буферами движка (`srv_cap`, `:4115-4116`). Единственная претензия к OFF-пути — не код, а процесс: правка
`srv_run` попала в общий файл, и её следовало бы завернуть под тот же `static const bool`, чтобы OFF-путь не
отличался вообще ничем.

---

## 6. Чего я не проверял (честные границы)

* Не собирал и не запускал: docker/GPU запрещены, поэтому все «что ломается первым» — вывод из кода, а не
  воспроизведение. Приоритет между Б-2 и Р-2 может поменяться, если `bd` на практике срабатывает чаще, чем
  следует из `ragged`.
* Не мерил, как часто lookup даёт совпадение ≥ 12 на реальном агентском трафике (`FLASH_BLK_HI=12`); от этого
  зависит доля шагов, где `FLASH_DFLASH_BATCH=1` вообще достижим (Р-1). Это ровно один прогон с
  `FLASH_LK_STATS=1 FLASH_DFLASH_DEBUG=1` и `[lkstats] wide_share`.
* Не проверял `FLASH_DFLASH_PPC*` и `docs/DFLASH2-BATCH-IMPL.md` (stage 3) — их в дереве нет, это план.
* `FLASH_ELC=2` (l2u) и `FLASH_FZAR=3/4` (счётчики producer/AR) читал только по точкам входа
  (`flash.cu:3524,1421-1425`); их взаимодействие с широкими строками mode-B не разбирал.
