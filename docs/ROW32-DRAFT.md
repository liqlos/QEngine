# Откуда берутся токены черновиков строк 1..m−1, и почему строка 32 первая неверная

Дата: 2026-12-14. Дерево `/data/qe-wt/mig230`, HEAD `493de3d`. Только чтение `src/`, ничего не запускалось:
все ссылки — по снимку, номера строк — по нему же. Метки: **[код]** — прочитано в коде, **[вывод]** — логика по коду,
**[замер]** — цитируется из `docs/ROI-ROADMAP.md` / `docs/W32-COLLAPSE.md` / `docs/WIDE-BATCH-POLICY.md`.

## 0. Abstract (EN)

The verify rows' input tokens come from exactly one array: `svt_[slot * 65]` (row 0 = the anchor from `k_next_b`,
rows 1..L = the lookup drafts from `k_lk_pick_b`). Two writers per step, both on the last stage: `k_next_b`
(flash_batch.cuh:364, up to `k` = the *plain* plan, 2 in these arms) and `k_lk_pick_b` (:472, up to
`L <= blk_lmax_ <= 63`). Nothing writes or clears `svt_[L+1 .. 63]` — ever (flash_seq.cu:316 is the only memset,
at allocation). The `<<<1, 32>>>` in those kernels bounds *segments* (`kMaxSlots = 32`, flash.h:180), not drafts and
not rows: there is **no 32-draft ceiling** in the device path.
Two independent seams remain. (a) **Text**: not in the drafts at all — drafts can only shorten the accept (§5); the
real cause of the wrong text, found in parallel, is `NT_LAUNCH` stopping at 4 tiles = 32 rows, so `k_hcu` writes
`x_` only for rows < 32 and the mixer reads a stale row 32 (§5.1, uncommitted edit in the tree, not mine).
(b) **Acceptance**: the plan (rows) and the drafts come from different steps whenever one plan serves more than one
step — `BgReq.rows` is latched for `ahead` steps while `FLASH_PP_ROWSLIVE=0` / `FLASH_PPB_ROWS_PERSIST=1` are the
defaults, so rows above `1 + L` verify tokens the pick never wrote for that step. Dead rows are always a *suffix*, so
the first bad row is `1 + L`; with a 33-row plan and `L = 31` that is exactly **row 32**.

## 1. Карта: кто пишет какое слово

Вход строки t сегмента s батчевого шага — одно слово:

```c
// flash_batch.cuh:29  (k_bmeta, <<<1, MAXM>>> c :773)
bvt[t] = j >= 1 && fo[t - 1] >= 0 ? fo[t - 1] : svt[slot * (MAXM + 1) + j];   // j = t - srow[s]
```

`bvt_` — это ровно то, что увидит forward строки t; больше никто вход строки не меняет (кроме ветки сэмплинга,
`:725`). Значит вся родословная — в `svt_[slot * (MAXM + 1) + j]`, `j = 0..m-1`, строка слота = `MAXM + 1 = 65`
слов (`MAXM = 64`, flash.h:172). Писатели (в порядке исполнения шага, только на последней стадии — `:810`
`if (!p_.last()) ... return`):

| # | кто | строки | что пишет | сколько |
|---|---|---|---|---|
| 1 | `k_next_b` `<<<1,32>>>` flash_batch.cuh:358-365 | :800 | `v[0] = otok[bacc[s]]`, `v[1+i] = bdr[i*MAXM+s]` | 1 + `k` |
| 2 | `k_lk_pick_b` `<<<1,32>>>` :439-473 | :825 | `v[1+i] = csrc[i] \| hd[j+1+i]` | 1 + `L` |
| 3 | `set_slot_drafts` / `bcon_` (`c.dr`) :899, :1070 | :899 | плановые черновики грамматики | `c.nd` |
| 4 | `spec_state_set` flash_batch.cuh:1049-1053 | перед шагом | вся строка `SPEC_ROW` из релея `rel_` | 65 |

`k` в (1) — это `bk_` запуска, т.е. **простой** план (`FLASH_MTP_K=2` в этих армах), а не число черновиков плана:
`flash_pp.cpp:1201 x->batch_launch(..., n, bk_, g.currows.data())`. `L` в (2):

```c
// flash_batch.cuh:468-472
const bool lng = hi > 0 && len >= hi && lmax > k;
const int L = min(lng ? lmax : k, csrc ? cavail : n - 1 - j);
if (lng && L > k) em[s * (MAXM + 2) + MAXM + 1] = L;   // <- единственный канал «сколько нашёл» на хост
int* v = svt + slot * (MAXM + 1);
for (int i = 0; i < L; i++) v[1 + i] = csrc ? csrc[i] : hd[j + 1 + i];
```

`lmax = blk_lmax_` = `clamp(FLASH_BLK_LMAX, 0, MAXP - 1)` (flash_seq.cu:348/351), т.е. в этих армах ровно 32 при
`FLASH_BLK_LMAX=32`. Pick исполняется **только** при `if (blk_ && k > 0 && !dfl_step)` (:813) — при `k = 0` его нет
вовсе, и тогда в `svt_` за якорем лежит что было.

## 2. Четыре вопроса — четыре ответа

### 2.1 Цепочка заполнена до MAXM−1 или только до 32?

До `L` (и до `k` от `k_next_b`), но **не до MAXM−1 и не до 32** [код]. Верхняя граница — `blk_lmax_ <= MAXP-1 = 63`
(flash_seq.cu:348), цикл `:472` — последовательный в одном потоке (`threadIdx.x == s`), поэтому 33-й, 40-й, 63-й
черновик пишутся одинаково. Индексов `L+1 .. 63` не касается никто: `cudaMemset(svt_, ...)` есть ровно один раз,
при аллокации (flash_seq.cu:316); `sv_stash`/sv_load копируют всю строку, но из `vtok_` одиночного пути.

### 2.2 Ранний return в pick: `em` пишется, `svt_` — нет

Да, и это асимметрия, которую стоит держать в голове [код]:

```c
// flash_batch.cuh:450, :465
em[s * (MAXM + 2) + MAXM + 1] = 0;                                  // до всех проверок
if (len < mmin || (nolk && nolk[slot])) return;                     // svt_ не тронут вообще
...
if (lng && L > k) em[s * (MAXM + 2) + MAXM + 1] = L;                // и только в этом случае > 0
```

То есть `em[MAXM+1]` (он же `blk_got_[i]`, flash_batch.cuh:1180) — это *счётчик плана*, а не опись содержимого
`svt_`. Ноль в нём означает «план простой, k+1 строк», а не «svt_ пуст». Обратное тоже верно: ненулевой
`blk_got_` живёт до следующего pick'а, и план по нему может быть построен **позже**, чем написаны черновики
(см. §3).

### 2.3 Есть ли per-warp / ballot-путь, который останавливается на 32 черновиках?

Нет [код]. 32 в этом слое — это `kMaxSlots = 32` (flash.h:180: «slots stay 32: MAXM is the row budget of a launch
now, not the slot cap»), т.е. число **сегментов**:

* `k_lk_pick_b <<<1, 32>>>`: `const int s = threadIdx.x; if (s >= nseg) return;` (:447-448) — 32 сегмента, у каждого
  до 63 черновиков;
* `k_accept_b`, `k_next_b`, `k_draft0_b`, `k_bmeta_chain`, `k_hist_add_b` — та же схема «поток = сегмент»
  (:790, :794, :796, :800, :815);
* `k_bmeta <<<1, MAXM>>>` (:773) — поток = **строка**, 64 потока; комментарий там же фиксирует прошлый баг этого
  класса: «with 32 threads the rows above the block kept the previous step's position / KV base / slot / token
  (silently wrong at k >= 32, i.e. exactly the wide steps)». Это исправлено в `5efbbc0`, и именно это сделало строку
  32 живой [замер: ROI-ROADMAP §Обновление 00:40, однобитная изоляция].

Сканы матча 32 не ограничивают: `k_lk_scan_b` :388 `while (s < 64 && ...)` (устаревший комментарий на :368 всё ещё
говорит «<= 32»), `k_lk_scan_c_b` :423 так же; `__shfl_xor_sync` там редуцирует *позиции* кандидатов, а не черновики.
Одиночный путь (TP) раньше действительно обрывался на 32 — `k_vtok_lk` был «поток на черновик»; сейчас это
stride-цикл с прямым комментарием: `flash_kernels.cuh:7379 «[w64] k (the verify rows) can now reach MAXP - 1: one
thread per draft would stop at 32»` — но **сам запуск остался `<<<1, 32>>>`** (flash.cu:12214), что для stride-цикла
безопасно (L <= 63 покрывается вторым проходом потока 0).

### 2.4 План говорит 32 черновика, а pick нашёл L < 32: что заполняет остаток?

Ничего [код]. Остаток — содержимое `svt_` с прошлого шага (там `k_next_b` писал `1..k`, pick — `1..L'`) либо
вообще с любого более раннего шага, потому что memset'а нет. Формально: строки `1+L .. rows-1` верифицируются
токенами, которых этот шаг не производил. Да, строка 32 может нести старый токен, пока строки 1..31 несут свежие —
и это не гипотетика, а прямое следствие того, что план и pick взяты из **разных шагов** (§3).

## 3. Сайт: план строк и черновики берутся из разных шагов (персистентный PP-путь)

Цепочка плана в персистентном режиме (`FLASH_PPB_PERSIST=1`, дефолт; именно он в армах `bench/w64/*.sh`):

```
k_lk_pick_b -> em[s][MAXM+1] = L            flash_batch.cuh:470
  -> batch_finish: blk_got_[i] = e[MAXM+1]   :1180
  -> brows(...): rows = 1 + max(kb, L)       flash_capi.cpp:8016, 8118   (4 стража -> l0cap -> room -> quantum)
  -> BgReq.rows  (r.ahead = ahmax)           flash_capi.cpp:8025-8026   ahmax = max(1, min(4, 64/(kb+1)-1)) :7980
  -> BgSlot::rows = req.rows                 flash_pp.cpp:1013
  -> lkb::seg_rows(b.rows, b.rem, bk_, MAXP) flash_pp.cpp:1158  -> g.currows  (клэмп только по MAXP и rem!)
  -> batch_launch(..., g.currows.data())     flash_pp.cpp:1201
```

и обратная связь:

```c
// flash_pp.cpp:1243-1254
static const bool rows_live    = env_int("FLASH_PP_ROWSLIVE", 0) != 0;      // 0 по умолчанию
static const bool rows_persist = env_int("FLASH_PPB_ROWS_PERSIST", 1) != 0; // 1 по умолчанию
...
lkb::bg_after_step(b, c, blks[i], bad, eos, k, MAXM, MAXP, nrun, lq, rows_live, bst_.stops, bst_.parks, rows_persist);

// lk_budget.h:240-245
if (!persist && !live) b.rows = 0;
if (live) { LiveSlot ls{b.rem, b.room, b.pos, b.rows}; live_step(ls, blk, c, k, maxm, nrun, q); b.rows = ls.rows; }
```

`blks[i]` (т.е. L этого шага) читается и **никак не используется**, если `rows_live` выключен; `b.rows` остаётся
тем, что дал хост, пока группа в полёте. `bg_run` обновляет `b.rows` на каждом вызове, **но** только если
`!(rows_live_run && b.live_seen && (b.inflight || !b.toks.empty() || !b.steps.empty()))` (flash_pp.cpp:1011-1014) — при
дефолтном `ROWSLIVE=0` это условие всегда истинно, значит план шага N+ahead посчитан по `q.blk` последнего
**сданного** шага, а шаги N+1..N+ahead внутри группы идут с ним же.

Отсюда ровно то, о чём вопрос 2.4: между `rows` (числом строк, которое реально поедет в `k_bmeta`) и `1 + L`
(числом черновиков, которые pick написал в этом шаге) нет связи. В не-персистентном пути (`bahead`,
flash_capi.cpp:8440-8453; `srv_decode`) связь есть: `rows[i] = brows(...)` считается там же, где лежит последний
`q.blk`, и шаг один. Поэтому дефект и проявляется только в персистентном режиме с `ahead > 1`.

## 4. Почему это выглядит как «последняя строка первая неверная»

Мёртвые строки — всегда **суффикс** плана: пишутся 1..1+L, верифицируются 1..rows-1, `rows = 1 + L'` где `L'` —
L прошлого шага. Первая мёртвая строка = `1 + L`. Если план 33, а pick этого шага нашёл L = 31, то живы строки
1..31, мёртвая ровно одна — **строка 32**, и она первая неверная. Это и есть наблюдаемое «row index 32 is the first
bad one» [вывод; числа режимов — замер ROI-ROADMAP: 32 строки = 1026/1068/1105 tok/s, паритет 7/8; 33 строки =
неверный текст, паритет 0/4].

Что при этом ожидается в метриках: `accept` падает не до нуля (мертвы только хвостовые строки, а хвост как раз
приносит меньше всего), `rows/step` остаётся широким — то есть движок платит за 33 строки и принимает ~первые
живые. Это качественно совпадает с 0.466 против 1.000, но **объясняет не всё**: §5.

## 5. Граница этого объяснения: черновики не могут испортить текст [вывод]

Проверка приёма последовательная и всегда сравнивает черновик с **своим** argmax:

```c
// flash_batch.cuh:331
while (a < kl && vtok[r0 + a + 1] == otok[r0 + a] && otok[r0 + a] != EOS && otok[r0 + a] != EOS + 2) a++;
```

Чтобы дойти до итерации `a`, нужно, чтобы строка `a` уже была принята, т.е. её вход `vtok[r0+a]` был равен
argmax'у строки `a-1`. Значит все строки, чей выход попал в `em` (`:337-338 e[1+i] = otok[r0+i]`), стояли на
правильном префиксе, а первая строка с чужим входом — ровно та, на которой цикл останавливается, и её выход
отбрасывается. Токен «последней верифицированной строки» (`bacc[s] = r0 + a`, `:345`) тоже посчитан на правильном
входе. Поэтому **мёртвые черновики могут только укоротить приём; текст они не меняют**. (То же и в одиночном пути:
`k_accept` flash_kernels.cuh:7124-7135.)

Следствие: неверный текст в арме с 33 строками обязан приходить из состояния/скрытых строк, а не из `svt_`. Это
и подтвердилось в тот же час, см. §5.1.

### 5.1 Что на самом деле ломало текст: `NT_LAUNCH` останавливался на 4 плитках = 32 строки

Найдено параллельно другим агентом (в дереве лежит **незакоммиченная** правка `src/flash/flash.cu`, не моя; на
момент чтения `git diff --stat` = 8 вставок, 1 удаление):

```c
// src/flash/flash.cu:402-418 (рабочее дерево, HEAD 493de3d этого ещё не содержит)
// [w64] the ladder used to stop at 4 tiles = 32 rows (the MAXM of that era): with MAXM = 64 every row above the
// 32nd was left at the previous layer (k_hcu writes x_ only for tok <= 8*NT, so the row's mixer read prefill data).
// That was invisible while k_bmeta ran 32 threads (row 32 never entered the accept scan); it is the 33-row bug.
#define NT_LAUNCH(m, KERNEL, GRID, BLOCK, ...)      \
    const int nt_ = ((m) + 7) / 8;                  \
    ... else KERNEL<4>  ->  else if (nt_ == 4) ... KERNEL<8>
```

Согласуется с кодом ядра [код]: `k_hcu` (flash_kernels.cuh:959-964) держит `__shared__ __half hs[8 * NT][...]` и
циклы `for (j = 0; j < NT; j++)` с `tok = 8*j + ...`, т.е. пишет `x_`/`xh_` только для строк `tok < 8*NT`; при
`m = 33` и `NT = 4` строка 32 в `x_` не попадает, а MoE/mixer читает её из `x_` как есть (остаток прошлого слоя
или prefill). Это ровно «первая неверная строка = 32» и объясняет и паритет 0/4, и потерю приёма (черновики
считаются на испорченных скрытых состояниях).

То есть **баг 33-й строки не в черновиках**: он в ступенчатом запуске HC-ядер, и после его правки мой §3 остаётся
вторым, независимым дефектом — он не портит текст, но отнимает приём на широких шагах (и именно он объясняет,
почему `accept` на W32 держится заметно ниже 1.0 даже тогда, когда матч есть).

## 6. Решающая проба

### 6.1 Одна правка на хосте: сколько строк шага не написал прошлый pick

Ничего не пересобирая в ядрах, вставить в `Worker::batch_finish` сразу после цикла `:1176-1197` (там уже есть
`bsrow_h_`, `bseg_h_`, `bslots_`, `blk_got_`, `brps_`, и `svt_` уже синхронизирован `:1147`):

```cpp
// [dbg-drafts] FLASH_DBG_DRAFTS=1: план шага, L пика и первые 40 слов svt_, которые устройство будет верифицировать
static const bool dbg = env_int("FLASH_DBG_DRAFTS", 0);
if (dbg && p_.rank == 0) {
    static std::vector<int> sv;
    static int prev_blk = 0;
    static long long stp = 0;
    sv.resize(slots_.size() * (MAXM + 1));
    CUDA_CHECK(cudaMemcpy(sv.data(), svt_, sv.size() * 4, cudaMemcpyDeviceToHost));  // синхронно: шаг уже кончился
    for (int i = 0; i < bnseg_; i++) {
        const int sl = bslots_[i], rows = bsrow_h_[i + 1] - bsrow_h_[i];
        const int dead = std::max(0, rows - (prev_blk > 0 ? 1 + prev_blk : brps_));  // строки, которых прошлый pick не писал
        fprintf(stderr, "[drafts] %lld seg %d slot %d | rows %d lim %d k %d | L(next) %d | dead %d%s |", stp, i, sl, rows,
                bseg_h_[MAXM + i], brps_ - 1, blk_got_[i], dead, dead ? " DEAD_ROWS" : "");
        for (int j = 0; j < std::min(rows, 40); j++) fprintf(stderr, " %d", sv[(size_t)sl * (MAXM + 1) + j]);
        fprintf(stderr, "\n");
    }
    prev_blk = blk_got_[0];
    stp++;
}
```

Это ровно «распечатать 40 токенов черновиков, которые устройство будет верифицировать, рядом с планом»:
`rows`/`lim` — что поедет, `L(next)` — что pick положил, `dead` — расхождение. При `dead > 0` мёртв хвост из
`dead` строк, первая мёртвая = `rows - dead`.

### 6.2 То же без правки кода: штатные ручки

* `FLASH_PP_ROWSLIVE=1` — план следующего шага считается от `blks[i]` этого шага (`live_rows`, lk_budget.h:220-231),
  т.е. `rows = 1 + L` по определению. **Однобитный эксперимент:** если `accept`/tok/s на W32 при этом растут —
  виноват именно рассинхрон план/черновики.
* `FLASH_PPB_ROWS_PERSIST=0` — `b.rows = 0` каждый шаг, план всегда `k+1`; широких шагов не будет (контроль).
* `FLASH_DBG_DRAFTS` (6.1) вместе с `FLASH_LK_STATS=1` — чтобы видеть, на каких шагах `blk` просел.
* Для семантической сверки (тёплая фикстура `repeat`, период P): ожидаемый черновик `j` = `hist[hist.size()-P+j]`;
  сравнить с напечатанными словами `sv[...]`. Это отличает «протух на один шаг» от «протух давно» и от «свежий,
  но модель ушла».

### 6.3 Матрица вердиктов

| что видно | вывод |
|---|---|
| `dead > 0` на большинстве шагов, и `FLASH_PP_ROWSLIVE=1` поднимает `accept` | причина — рассинхрон плана и черновиков (§3), чинить план |
| `dead == 0` почти всегда | мёртвых строк нет; `accept` ниже 1.0 объясняется качеством матча, а не планом |
| `dead > 0`, но ROWSLIVE не меняет ни `accept`, ни tok/s | мёртвые строки есть, но приём режется не ими (мертвы только хвостовые строки — они и так почти не принимаются) |
| текст неверный, `dead == 0`, паритет 0/4 | путь черновиков невиновен — это §5.1 (`NT_LAUNCH`/`k_hcu`) и подобные ему «строка выше 32 не посчитана» |

## 7. Что чинить, если подтвердится §3

1. Минимум: `seg_rows(min(b.rows, 1 + blk))` — план строк не может быть шире черновиков, которые pick только что
   положил (по сути встроить `live_rows` в `seg_rows` и сделать `FLASH_PP_ROWSLIVE=1` дефолтом).
2. Дополнительно: после pick'а затирать `svt_[L+1 .. MAXM-1]` черновиками `k_next_b` (они уже там для 1..k) или
   нулём — тогда мёртвая строка верифицирует заведомо неверный токен, а не «токен из прошлого», и провал приёма
   становится детерминированным и диагностируемым (сейчас он зависит от совпадения с прошлым шагом).
3. Для `k = 0` (`blk_` вообще не пишет) — то же самое: план `k+1` строк, содержимое `svt_[1..]` не определено.

## 8. Снимок

| файл | что смотреть |
|---|---|
| `src/flash/flash_batch.cuh` | 14-30 `k_bmeta`; 331 приём; 339-345 `svh`/`svp`/`bacc`; 358-365 `k_next_b`; 439-473 `k_lk_pick_b`; 773 запуск `k_bmeta`; 790-800 приём/MTP/`k_next_b`; 813-827 блок lookup; 1176-1197 `blk_got_`; 998 `drh_` (готовая поверхность для дампа) |
| `src/flash/flash.h` | 172 `MAXM=64`; 174 `kMaxStepOut=64`; 180 `kMaxSlots=32`; 248 `MAXP=64`; 1506-1510 `bseg_h_`/`bsrow_h_`/`blk_got_`; 1517 `blk_min_=8` |
| `src/flash/flash_seq.cu` | 316 единственный memset `svt_`; 338-351 `blk_`/`blk_hi_`/`blk_lmax_` |
| `src/flash/flash_pp.cpp` | 1011-1014 обновление `b.rows`; 1158-1159 `seg_rows`; 1201 запуск; 1243-1254 `rows_live`/`rows_persist`/`blk` |
| `src/flash/flash_capi.cpp` | 7980 `ahmax`; 8016/8118 `brows`; 8025-8026 `BgReq.rows/ahead` |
| `src/lk_budget.h` | 220-231 `live_rows`/`live_step`; 236-242 `seg_rows`; 245-256 `bg_after_step` |
| `src/flash/flash_kernels.cuh` | 959-964 и 1040-1085 `k_hcu` (строки `tok < 8*NT`); 7124-7135 `k_accept`; 7325-7357 `k_lk_emit`; 7378-7381 `k_vtok_lk` |
| `src/flash/flash.cu` | 402-418 `NT_LAUNCH` (в дереве правка соседа); 12214 `k_vtok_lk<<<1,32>>>`; 12263 `k_next`; 12480 `k_lk_emit` |
