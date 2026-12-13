# UPSTREAM-STATE: что bpx03/QEngine уже умеет сам

Снимок: **2026-12-14**, репозиторий `/data/qe-wt/mig230`, ветка `feat/w64-pp` (HEAD `faeb67e` + незакоммиченные
правки в `src/flash/flash_capi.cpp`). Upstream: <https://github.com/bpx03/QEngine>.
Источники — GitHub API (`/tags`, `/commits`, `/branches`, `/pulls`) и локальные объекты клона
(`git grep <sha>`, `git diff <sha>..feat/w64-pp`). Docker и GPU-замеры не использовались: всё, что ниже сказано
про upstream, прочитано из кода и API, а не измерено.

## 0. Главное

1. **Upstream не двигался с нашего merge-base.** Новейший тег — `v2.3.0` (13.12.2026, коммит `df5f18d`);
   `main` указывает на тот же `df5f18d`, коммитов после него нет, ветка в upstream одна, релизов (GitHub Releases)
   нет вовсе. Значит колонки «upstream at v2.3.0» и «upstream at latest tag» в таблице §2 **совпадают**, а
   «переезжать на новее» сейчас некуда.
2. **Шесть из семи фич из задания — это код самого upstream**, а не наш: `k_moe_dn_g`, персистентный конвейер
   (`ppb`), n-gram/lookup-путь, DFlash2, батчевый MTP (`QE_DF_BATCH`) и кэш CUDA-графов по форме (`qe_graph_info`)
   существовали до форка (есть уже в `v2.2.0`) либо пришли в `v2.3.0`. Форк их не писал; от `v2.3.0` отличаются
   всего 18 файлов в `src/` (+1517/−195) и 6 в `server/`.
3. **Действительно fork-only:** широкая проверка 44/64 строки (`MAXM`/`MAXP`), бюджет строк персистентного
   конвейера (`lkb::seg_rows` и родня), DFlash2 на последней стадии PP (WIP, по умолчанию выключен),
   корпус ответов (#125), порядок выселения по прогнозу возврата (#126), `lk_shadow`, ops-мелочи
   (`FLASH_VRAM_IDLE_MS`, `FLASH_EC_KEEP_MB`, `pin_stats`, `staging`, слот-политика).

## 1. Факты об upstream (проверяемые)

| что | значение | источник |
|---|---|---|
| новейший тег | `v2.3.0` → commit `df5f18d2f4c32adc73c4c0790882c4b6ea7a4cf5`, дата коммита 2026-12-13T07:17:38Z | <https://api.github.com/repos/bpx03/QEngine/tags>, <https://github.com/bpx03/QEngine/commit/df5f18d2f4c32adc73c4c0790882c4b6ea7a4cf5> |
| предыдущий тег | `v2.2.0` → `ad5e02082128cece054b9bf25c8691f8a26fa4a4`, 2026-12-11T21:04:45Z | <https://api.github.com/repos/bpx03/QEngine/tags>, <https://github.com/bpx03/QEngine/commit/ad5e02082128cece054b9bf25c8691f8a26fa4a4> |
| ветки | только `main` = `df5f18d` | <https://api.github.com/repos/bpx03/QEngine/branches> |
| коммиты после `v2.3.0` | **нет** (первый элемент `/commits` — сам `df5f18d`) | <https://api.github.com/repos/bpx03/QEngine/commits?per_page=15> |
| GitHub Releases | 0 объектов (теги есть, релизов нет) | <https://api.github.com/repos/bpx03/QEngine/releases> |
| дельта `v2.3.0` к `v2.2.0` | 60 файлов, +4383/−488 | `git diff --stat 5a8f041 df5f18d` (локально: `60 files changed, 4383 insertions(+), 488 deletions(-)`) |
| локальный ref тега | `refs/qengine-upstream/v2.3.0` = annotated tag `3e68093` → `df5f18d`; локального тега `v2.3.0` в клоне нет | `git show-ref | grep 2.3.0` |
| наш PR #124 (PP lookup) | **closed, merged=false** — влит squash-коммитом в 2.3.0 по политике релиза | <https://github.com/bpx03/QEngine/pull/124> |
| наш PR #125 (корпус ответов) | open, `pr/corpus-persist` | <https://github.com/bpx03/QEngine/pull/125> |
| наш PR #126 (порядок выселения) | open, `pr/return-order` | <https://github.com/bpx03/QEngine/pull/126> |
| чужие open PR на дату снимка | #133, #132, #120, #119, #97, #67, #66, #65, #30, #29, #27 — в 2.3.0 не вошли | <https://api.github.com/repos/bpx03/QEngine/pulls?state=open> |

## 2. Таблица: фича × upstream × действие

Колонки «upstream @ v2.3.0» и «upstream @ latest» совпадают (других тегов нет); это одна и та же колонка, разбитая
по требованию формата. Ссылки `#L…` ведут на blob тега `v2.3.0`.

| фича | ours (file:line, `feat/w64-pp`) | upstream @ v2.3.0 | upstream @ latest (= v2.3.0) | действие |
|---|---|---|---|---|
| **Grouped MoE down-projection `k_moe_dn_g`** | только размеры под 64 строки: `src/flash/flash.h:169-172` (`MAXM=64` + комментарий «the grouped MoE down-projection (k_moe_dn_g) size it»), `src/flash/flash_kernels.cuh:6961-6969` (`extern __shared__ long long dn_smem[]`), `src/flash/flash.cu:2652-2655` (opt-in `cudaFuncSetAttribute` на устройство), `src/flash/flash_kernels.cuh:5903,5991` (stride-цикл `e < m*TOPK` при `m` до 64) | сам кернел: `src/flash/flash_kernels.cuh#L6952`, запуск `src/flash/flash.cu#L8431`, статическая shared-память, `MAXM=32` (`src/flash/flash.h#L148`) | то же | **keep ours** как «upstream + наш размер»: отдавать в upstream нечего, пока upstream не захочет >32 строк |
| **Batched MTP** (черновики MTP в батчевом запуске) | своего кода нет: `src/engine.cpp`, `src/engine.h`, `src/dflash.cpp` **идентичны upstream** (`git diff --stat` пуст); наши правки — маски/счётчики строк: `src/flash/flash_batch.cuh:332,771`, `src/flash/flash_kernels.cuh:7357` | `src/engine.cpp#L5080` («batched steps draft with MTP»), `#L6172` (`QE_DF_BATCH`, по умолчанию 2 на одной карте), `#L6269`; есть уже в `v2.2.0` (`QE_DF_BATCH` — 8 упоминаний в `engine.cpp` того дерева) | то же | **drop ours**: это upstream, наш вклад — только широкие маски |
| **Персистентный конвейер `ppb`** | сам конвейер — upstream; наши слои: `src/flash/flash_pp.cpp:1158` (`lkb::seg_rows`), `:1027-1029` (`FLASH_PPB_REBALANCE`/`lkb::rebalance`), `:1243-1254` (`bg_after_step`), `src/lk_budget.h:47,135,145` | `src/flash/flash_capi.cpp#L506` (`ppb_out`), `#L587` (`PpEngine* ppb`), `#L638` (`ppb_quiesce`); `src/flash/flash_pp.cpp#L1014`, `#L1137-L1139`, `#L1231`; есть уже в `v2.2.0` | то же | **merge carefully**: конвейер upstream, наш бюджет строк — отдельный слой (§3.3) |
| **Lookup / n-gram путь** (кернелы скана/пика, формат, row-cache) | ядро — upstream; наши добавки: `src/lk_budget.h:82` (`draft_rows`), `:93` (`long_pick`), `:106` (`aimd_width`), доля в `cap` (`:41-…`), `src/flash/flash_capi.cpp:8257-8277` (`FLASH_LK_AIMD`, `lkb::cap`, `draft_rows`), `:756,8181` (широкие маски строк) | `src/flash/ngram_ahead.h`, `src/flash/ngram_fmt.h` (новый в 2.3.0), `src/ngram_rowcache.h`, `src/lk_budget.h#L13` (`ScanWin`), `#L26` (`Ring`), `#L41` (`cap`); `FLASH_PP_LOOKUP` — `src/flash/flash_capi.cpp#L5315`, `src/flash/flash_seq.cu#L334`; план строк — `src/flash/flash_capi.cpp#L8104-L8122` | то же | **merge carefully**: путь upstream, политика ширины наша; `FLASH_LK_AIMD` по умолчанию 0 |
| **DFlash2 (single / TP2)** | своего кода нет: `src/dflash.cpp` идентичен upstream; наши правки — только батчевая ветка: `src/flash/flash_dfl.cuh:1342-1372` (`k_dfl_next_b`), `src/flash/flash_batch.cuh:804-805,973-976` | `src/dflash.cpp`, `src/flash/flash_dfl.cuh`, `QE_DF_BATCH` (`src/engine.cpp#L6172`), ручки — `docs/advanced.md#L580-L586` | то же | **keep** (upstream), наш вклад — только PP-вариант |
| **DFlash2 на последней стадии PP** | `src/flash/flash_batch.cuh:804-805` (`FLASH_DFLASH_PP`), `:973-976`, `src/flash/flash_dfl.cuh:1342-1372`, транспорт tap-строк в `src/flash/flash_pp.cpp`; флаг по умолчанию **0** | **нет**: гейт `p_.pp()` не пускает драфтер на PP-стадию, батчевый шаг не вызывает `dfl_block` (`docs/CHECKPOINT.md`) | нет | **keep ours**, но это WIP: −14…−16 % к MTP, приём 77.3 % на `fresh` (§3.4) |
| **Wide rows (44/64 строки проверки)** | `src/flash/flash.h:141` (`IDX_TAIL=128`), `:172` (`MAXM=64`), `:180` (`kMaxSlots=32`), `:248` (`MAXP=64`), `:2482` (`kLkWords=65`); `src/common.h:67` (`kMaxBatchRows=64`); `src/kernels/head4r.cuh:9`; `src/flash/flash_pp.cpp:927,1250`; `src/flash/flash_capi.cpp:756,8181` | `MAXM=32` (`src/flash/flash.h#L148`), `MAXP=17` (`#L222`), `IDX_TAIL=32`; на `v2.2.0` ровно то же (`flash.h:146/217`) | то же | **keep ours** (fork-only), с оговоркой из §3.2: измеренный оптимум — 16 строк |
| **Кэш CUDA-графов по форме шага** | **не тронут**: `qe_graph_info` и бюджет графов — upstream-код (`src/flash/flash_capi.cpp:9589-9607` — смещённые строки того же кода); наши правки только про DFlash2-в-графе: `src/flash/flash_batch.cuh:804-805,973-976` | `src/flash/flash_capi.cpp#L9398` (`qe_graph_info`), `src/flash/flash.cu#L4344` (`FLASH_GRAPH_MB`), `src/flash/graph_oom.h`, `server/engine.py#L298`; есть уже в `v2.2.0` | то же | **drop ours**: это upstream, наш вклад — вариант «шаг драфтера вне графа» |
| **Корпус ответов (#125)** | `server/corpus_store.py` (новый, +121), `QE_CORPUS_FILE`, `.bak`-поколения, обрезка рваного хвоста, граница 70 % кольца | нет (grep `corpus_store`/`CORPUS_FILE` по дереву `df5f18d` пуст; `CORPUS_FILE` встречается только в `flash_main.cpp` как чужое имя) | нет | **keep ours**; PR #125 уже открыт — не дублировать |
| **Порядок выселения по прогнозу (#126)** | `server/return_pred.py` (новый, +201), `src/flash/kv_evict.h` (+97), `FLASH_RETURN_ORDER`, `FLASH_EVICT_MIN_IDLE_S`, `QE_RETURN_STATS` — по умолчанию выключено | нет | нет | **keep ours**; PR #126 открыт |
| **Теневая статистика lookup** | `src/lk_shadow.h` (новый, 469 строк), `tests/lk_shadow_unit.cpp`, фид из сервера (`FLASH_LK_SHADOW`) | нет | нет | **local-only**: диагностика, в upstream не предлагать |
| **Ops-мелочи** | `src/flash/vram_idle.h` (+23, `FLASH_VRAM_IDLE_MS`), `FLASH_EC_KEEP_MB`, `src/pin_stats.h` (+26), `src/staging.h` (+37), `src/slot_policy.h` (+15, защищён только новейший диалог), конечное состояние KV после `drop_rows` | нет | нет | **local-only / отдельные PR по желанию** |

## 3. Разбор по семи фичам из задания

### 3.1 `k_moe_dn_g`, батчевый MTP, `ppb`, кэш графов — это upstream, а не мы

Проверка одна и та же для всех четырёх: имя встречается в дереве `df5f18d` там же, где у нас, а файлы, которые
эти пути реализуют, **побайтово совпадают** с upstream.

Таблица «файл → совпадает ли с upstream» (`git diff --stat df5f18d..feat/w64-pp -- <файлы>`, пустой вывод = совпадает):

| файл | совпадает |
|---|---|
| `src/engine.cpp`, `src/engine.h`, `src/dflash.cpp`, `src/flash/ngram_ahead.h`, `src/flash/ngram_fmt.h`, `src/ngram_rowcache.h` | да |
| `src/flash/flash.cu`, `src/flash/flash_kernels.cuh`, `src/flash/flash_capi.cpp`, `src/flash/flash_pp.cpp`, `src/flash/flash_batch.cuh`, `src/flash/flash_dfl.cuh`, `src/lk_budget.h` | нет (наши правки, см. §2) |

Отсюда вердикт: «групповой MoE down-projection» (`k_moe_dn_g`, `src/flash/flash_kernels.cuh#L6952`), батчевый MTP
(`src/engine.cpp#L5080`, `#L6172`), персистентный конвейер (`src/flash/flash_capi.cpp#L587`, `src/flash/flash_pp.cpp#L1014`,
`#L1137-L1139`) и кэш графов (`src/flash/flash_capi.cpp#L9398`, `src/flash/flash.cu#L4344`) — **upstream-код**.
Мы его не писали и не должны «переиспользовать»: наши правки в этих файлах служат только широкой проверке
(64 строки) и DFlash2-в-PP.

Важное следствие про `ppb`: `v2.3.0` уже содержал персистентный конвейер, но **терял длинные lookup-планы** —
`src/flash/flash_pp.cpp#L1137-L1139` клампит строки сегмента по `b.lim + 1`, а `b.lim` сбрасывается в `k` после каждого
шага (`#L1231`), поэтому план `1 + lmax` исполняется один раз после простоя. Разбор и числа — в `docs/UPSTREAM-LOOKUP-GAP.md`
(release 315.7/323.7 tok/s против миграции 537.6/684.8 на `edit`, c=1). Это и есть единственное функциональное
различие «наш lookup против upstream-lookup» — не в кернелах, а в бюджете строк.

### 3.2 Широкая проверка (44 → 64 строки) — fork-only

`MAXM` (строки запуска) и `MAXP` (строки forward) подняты 32/17 → 64/64 (`src/flash/flash.h:172,248`), вместе с ними
маски нефинитных строк 32 → 64 бита (`src/flash/flash_capi.cpp:756,1528,8181`, `src/flash/flash_pp.cpp:927,1250`),
`IDX_TAIL` 32 → 128 (`flash.h:141`), `kLkWords` 32 → 65 (`flash.h:2482`), `kMaxBatchRows`/`kH4MaxRows` → 64
(`src/common.h:67`, `src/kernels/head4r.cuh:9`), stride-цикл в `k_jobs`/`k_jobs_p` (`flash_kernels.cuh:5903,5991`),
динамическая shared-память в `k_moe_dn_g` (`flash_kernels.cuh:6961-6969` + `flash.cu:2652-2655`).

upstream этого не имеет и не просил: на `v2.3.0` `MAXM=32`/`MAXP=17` (blob `#L148`, `#L222`), на `v2.2.0` — то же.

Измерения (`docs/WIDE64.md` §7.2, сборка `w64-fix5b`, PP 23/17, c=1, 300 токенов): lookup off 319/331 tok/s;
**W16 — оптимум 675/794 (2.1x/2.4x)**; W32 475/523; W48 403/448; W60 373/415. То есть выше 16 строк шаг дорожает
быстрее, чем растёт приём (mean accepted 11.96 → 8.54 → 7.12, доля принятых 84 → 57 → 40 %). На копирующих
нагрузках ширина окупается: `repeat` 730/850 у 64-строчной сборки против 215/75 у 44-строчной, `edit2` 736 против 875.
Цена шага из профиля — `10.71 + 0.424·rows` мс (R² 0.93, `docs/SM86-PROFILE.md`), поэтому «шире» без модели
стоимости проигрывает.

### 3.3 Бюджет строк персистентного конвейера — fork-only и это главный кандидат в upstream

`lkb::seg_rows` (`src/lk_budget.h:135`) выводит `lim` из `rows`, а не наоборот, и вызывается в `bg_task`
(`src/flash/flash_pp.cpp:1158`); после шага — `lkb::bg_after_step` (`:1254`, `lk_budget.h:145`), который обновляет
`pos/rem/stop/park` и (при `FLASH_PP_ROWSLIVE`) строки следующего шага. Плюс доля в `lkb::cap`
(`lk_budget.h:41`, вызов `flash_capi.cpp:8269`) и `draft_rows`/`long_pick` (`:82`, `:93`).

`FLASH_PP_ROWSLIVE` (по умолчанию 0), `FLASH_PPB_ROWS_PERSIST` (по умолчанию 1), `FLASH_PPB_REBALANCE`
(по умолчанию 1) — всё это нашего письма; в upstream (`src/lk_budget.h#L13-L41`) есть только `ScanWin`/`Ring`/`cap`/`fit`,
пришедшие из нашего же PR #124 squash-коммитом в 2.3.0.

### 3.4 DFlash2 на последней стадии PP — fork-only, WIP

upstream держит драфтер на одиночном пути и (опционально) на батчевых шагах одной карты через `QE_DF_BATCH`
(`src/engine.cpp#L6172`), но не на стадии конвейера: гейт `p_.pp()` закрыт, батчевый шаг `dfl_block` не вызывает.

Наши коммиты сняли это: загрузка драфтера на последней стадии (`1b0ca5e`), батчевая цепь `k_dfl_next_b`
(`src/flash/flash_dfl.cuh:1342-1372`), вариант «шаг драфтера вне графа» `FLASH_DFLASH_PP=2` (`src/flash/flash_batch.cuh:973-976`).
Результат (`docs/WIDE64.md` §8.1, PP 20/20, `--mtp-k 6`, c=1, edit/fresh):

| вариант | приём edit | приём fresh | edit, tok/s | fresh, tok/s |
|---|---|---|---|---|
| MTP без драфтера | 99.6 % | 81.9 % | **376.8** | **351.7** |
| DFlash2 `FLASH_DFLASH_PP=1` (шаг в графе) | 99.6 % | 0.3 % | 347.7 | 93.6 |
| DFlash2 `FLASH_DFLASH_PP=2` (шаг после графа) | 94.4 % | 77.3 % | 321.9 | 294.9 |

Драфтер в PP **работает**, но **медленнее MTP на 14–16 %**; `=3` (без D2H) непригоден, потому что `bases[]` — это
KV-периоды, а не позиции (падение приёма до 31 %). Значит в upstream это отдавать рано.

### 3.5 Lookup / n-gram словарь — ядро upstream, политика наша

Сам путь (скан кольца корпуса, пик, формат n-gram, row-cache) — upstream: `src/flash/ngram_ahead.h`,
`src/flash/ngram_fmt.h` (появился в 2.3.0), `src/ngram_rowcache.h`, кернелы `k_lk_scan_b`/`k_lk_pick_b`;
`v2.3.0` вдобавок принёс `src/lk_budget.h` (`ScanWin`/`Ring`/`cap`/`fit`) и флаг `FLASH_PP_LOOKUP`
(`src/flash/flash_capi.cpp#L5315`, `src/flash/flash_seq.cu#L334`) — это результат нашего PR #124.

Наше поверх: `FLASH_LK_CORPUS_CIRC` (кольцо без кручения), `FLASH_LK_SHADOW*` (`src/lk_shadow.h`), бюджет строк
(§3.3), гибридная ширина `lkb::aimd_width` (`lk_budget.h:106`, `flash_capi.cpp:8257-8262`).
Последняя **измерена и отклонена**: фиксированный W16 даёт 674/792 tok/s, AIMD — 463/567, на тёплой фикстуре
AIMD-арм упал вовсе; `FLASH_LK_AIMD` остаётся выключенным. Причина видна из профиля: доля принятых ещё 84 % при
16 строках, то есть сигнал «приём» не видит роста стоимости шага.

### 3.6 Кэш CUDA-графов по форме шага — целиком upstream

`qe_graph_info` (`src/flash/flash_capi.cpp#L9398`), бюджет `FLASH_GRAPH_MB` (`src/flash/flash.cu#L4344`),
`src/flash/graph_oom.h`, вытеснение графов и отчёт в `/api/stats` (`server/engine.py#L298`) — всё это есть в
`v2.2.0` и `v2.3.0`. «Комментарий `steps of 4: few cached batch graphs`» (`src/flash/flash_capi.cpp:8272`) — тоже
upstream-текст. Наш единственный вклад в эту область — вынести шаг DFlash2 из захваченного графа
(`FLASH_DFLASH_PP=2`), потому что внутри графа host-часть протокола (`dfl_tr_step`/`dfl_bind`/`dfl_catchup`)
исполняется только на захвате.

### 3.7 Корпус ответов и порядок выселения — наши, и уже в PR

`server/corpus_store.py` (+121) и `server/return_pred.py` (+201 с `kv_evict.h` +97) в upstream отсутствуют
(grep по `df5f18d` пуст). Оба решения уже отправлены: <https://github.com/bpx03/QEngine/pull/125>,
<https://github.com/bpx03/QEngine/pull/126> — то есть это не «переизобретение», а ожидающий PR. Первое включено
по умолчанию (файл корпуса), второе — нет (`FLASH_RETURN_ORDER` по умолчанию 0).

## 4. Что из наших коммитов — upstream-quality

Рекомендации по каждому слою (`feat/w64-pp` = 23 коммита от `68e7021`, из них кода — 13 файлов, +410/−116).

| слой / коммиты | вердикт | почему |
|---|---|---|
| `lkb::seg_rows` + `bg_after_step` + вызовы в `bg_task` (в `68e7021`, а не в W64-раунде) | **upstream-quality, главный PR** | исправляет потерю длинных lookup-планов (`flash_pp.cpp#L1137-L1139` в upstream), маленький, покрыт `tests/pp_bg_unit.cpp` и `tests/lk_budget_unit.cpp`; даёт 315.7 → 537.6 → 684.8 tok/s (`docs/UPSTREAM-LOOKUP-GAP.md` §2) |
| публикация `blk_last`/`blk_full` в `ppb_apply` (`faeb67e`) | **upstream-quality, 2 строки** | на pp-persistent пути обратная связь не публиковалась **вовсе** — это дефект upstream, не зависящий от AIMD (`src/flash/flash_capi.cpp:825-826` в нашем дереве) |
| `3b6a878` + `5efbbc0` (dynamic shared memory `k_moe_dn_g`, защёлка на устройство) | **только вместе с широкой проверкой** | при `MAXM=32` атрибут не нужен; отдельный PR смысла не имеет |
| `5efbbc0` (k_bmeta на `MAXM` потоков, буфер `lk_`/`k_lk_agree`, stride в `k_vtok_lk`) | **в upstream не отправлять, в форке обязательны** | дефекты достижимы только при `MAXM>32`; без них числа при `k>=32` недостоверны (`docs/REVIEW-W64.md`, 4 находки) |
| `03be622` (row caps кратны 4) | **fork-only** | ограничение 65 строк, у upstream его нет |
| `9d9739d` (44-строчная проверка на PP) | **fork-only feature** | upstream не имеет широкой проверки; максимум — RFC с замерами |
| `faeb67e` (AIMD) | **оставить за флагом, не предлагать** | измерено хуже фиксированного W16; ценен юнит-тест чистой функции |
| `server/corpus_store.py` (#125), `server/return_pred.py` (#126) | **уже PR** | не дублировать, ждать ревью |
| `src/lk_shadow.h`, `bench/w64/*`, `docs/REF-*.md`, `docs/REF-STRATA-*` | **не отправлять** | диагностика, локальный стенд, чужие замеры (seppia/strata) |

## 5. Что никогда не должно покинуть форк в текущем виде

1. `FLASH_DFLASH_PP=1` — воспроизводимо ломает приём на `fresh` (0.3 %) и даёт 93.6 tok/s вместо 351.7: незахваченное
   host-состояние внутри CUDA-графа.
2. `FLASH_DFLASH_PP=3` — падение приёма до 31 %: `bases[]` трактуется как позиция, хотя это KV-период.
3. `FLASH_DFLASH_PP=2` как «готовая фича» — работает, но −14…−16 % к MTP; нужен перенос шага в конец `batch_finish`
   и замена `spos_` на `svpos_[slots[0]]` (`docs/REVIEW-DFLASH2-PP.md`).
4. Компиляционные константы `MAXM/MAXP = 64` как поведение по умолчанию: требуют ≥99 КиБ dynamic shared memory
   и меняют форму шага; upstream это не примет без данных о выигрыше.
5. `FLASH_LK_AIMD` — политика, которая проигрывает константе; держать только с тестом и выключенной.
6. `src/lk_shadow.h` и `bench/w64/results/*` (десятки тысяч строк артефактов) — локальная диагностика.

## 6. На что rebase-иться

Сейчас — **никуда**: `v2.3.0` (`df5f18d`) уже предок `feat/w64-pp` через merge `68e7021`, новых коммитов upstream
нет. Когда выйдет следующий тег:

| вариант | команда | цена |
|---|---|---|
| merge (как `68e7021`) | `git merge refs/qengine-upstream/<newtag>` | сохраняет 184 коммита истории форка; конфликты ожидаются в тех же 12 файлах (`flash.h`, `flash_pp.cpp`, `flash_capi.cpp`, `lk_budget.h`, `CMakeLists.txt`) |
| rebase только W64-раунда | `git rebase --onto <newtag> 68e7021 feat/w64-pp` | переписывает 23 коммита, из них код — 13 файлов (+410/−116), остальное `docs/` и `bench/w64/`; дешево |
| ветка под upstream-PR | `git checkout -b pr/rows <newtag>` + только hunks `seg_rows`/`bg_after_step` (+ при желании 2 строки публикации `blk_*`) | без `MAXM/MAXP`, без новых флагов; прогон их `ctest` (30 тестов) |

Чего в upstream-PR не тащить: `docs/REF-*.md`, `bench/w64/results/*`, `docs/SEPPIA|STRATA*`, `src/lk_shadow.h`,
`FLASH_DFLASH_PP*`, 64-строчные константы.

## 7. Границы этого отчёта

* Docker и GPU-задания запрещены условиями задачи: **все** утверждения об upstream — из кода (`git grep <sha>`)
  и GitHub API, ни одно не подтверждено прогоном. Патч R1 из `docs/UPSTREAM-LOOKUP-GAP.md` не собирался.
* `file:line` даны по деревьям `df5f18d` (upstream) и `feat/w64-pp` (наши); после rebase/merge номера сдвинутся —
  привязка через `git grep <sha>` воспроизводима.
* Снимок API сделан 2026-12-14; если upstream выпустит тег, `/commits` и `/tags` покажут это сразу, а таблица §2
  потребует переписать колонку «latest».
* Числа производительности — из наших уже записанных артефактов (`bench/w64/results/*.json`, `docs/RESULTS.md`,
  `docs/WIDE64.md` §7.2/§8.1); они не перемерялись в этом отчёте.

