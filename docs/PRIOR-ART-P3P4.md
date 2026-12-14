# PRIOR-ART P3/P4: что уже сделано до нас

Дата: 2026-12-14. Автор: `prior-art-p3p4`. Предмет: два пункта плана — **P3** (честность по
запросам под спекулятивным декодированием, Cadence 2612.04294) и **P4** (EVROWS v2 — бюджет
строк, который учитывает, что выброшенная строка оплачивает полный проход стадии).

Как читать. **VERIFIED** — утверждение прочитано в первоисточнике (текст статьи, файл кода,
страница документации) и перепроверяется командой из §5. **INFERRED** — вывод, которого в
источнике нет: наша интерпретация или перенос на нашу топологию.

Что уже есть у нас по теме: `docs/REFS.md` (P10 Cadence, P11 PackLoop), `docs/PLAN-STATUS.md`
§7 (P3/P4), `docs/FRESH-PAPERS.md` §1.1 и §2.2, `docs/INDIVIDUAL-PROJECTS.md` §3 (leyten/shard),
`docs/W64.md` §5 (EVROWS). Этот документ их не заменяет, а доводит до уровня «файл и строка»:
где именно лежит реализация, какие у неё допущения и сколько стоит перенос.

---

## 0. Короткий ответ

| | ближайшая существующая реализация | чего в ней нет | что писали бы с нуля |
|---|---|---|---|
| **P3** | `Swapnil-Gandhi/PACE` — контроллер per-request slack budget в форке SGLang (`srt/managers/pace/*.py`, Apache-2.0) + алгоритм Cadence (статья, кода нет) | ветка про **SD**, а не про branch parallelism; нет нашего PP-шага в профиле задержки | per-slot ledger задержки (`H_r`, `R_r`), гейт `τ` в `alloc_rows`, гистограмма принятой длины на слот |
| **P4** | `Niko1221/Strata` — `CostModel::step_ms(k)` + `Controller::choose()` (73 строки C++, стоимость прохода с `n=k+1` токенами в знаменателе) + DES `leyten/shard:engines/deepseek_v4/v4_pipe_sim.py` | ни один не моделирует **2-стадийный PP**; vLLM Adaptive Verification прямо отказывается работать под PP | целевая функция `value/ms` вместо `value/row` + измеренная кривая `T(rows)` + метрика «строк на принятый токен» |

---

## 1. P3 — честность по запросам под спекуляцией

### 1.1. Что именно ищем

Две разные вещи, и их нельзя путать:

1. **Метрика.** Как продакшн-движки сообщают о задержке **отдельного запроса** (TTFT/ITL/TPOT,
   очередь, распределение), чтобы можно было посчитать «сколько запросов стало медленнее
   AR-базлайна» — а не только средний tok/s.
2. **Митигация.** Есть ли реализация, которая **ограничивает** проигрыш отдельного запроса от
   чужой спекуляции: отключает/урезает SD запросу, чья задержка (очередь) вышла за порог X.

### 1.2. Найденные реализации

| repo | file | what | assumption | port cost |
|---|---|---|---|---|
| `Swapnil-Gandhi/PACE` (Apache-2.0, NeurIPS'26, ★1) | `sglang/python/sglang/srt/managers/pace/planner.py` L199-200; `controller.py` L38-95, L128-140; `metrics.py` | **готовая реализация per-request slack-бюджета**: `min_slack = min(deadline_r) - now`; `budget = t0 + rho * max(0, min_slack - t0)`; `deadline_r = last_token_r + tpot_slo`; deferral как управление составом батча (`ScheduleBatch.pace_split`), политики `off/cap/eager/pace`, `--pace-rho 0.8`; метрики `slo_met_tokens`, `requests_slo_met`, `branch_externality` [VERIFIED: клонировал, читал] | один декод-шаг = общий для батча; планировщик на хосте; SGLang-планировщик; overlap schedule выключен (`--disable-overlap-schedule`); калибровка предиктора `T(S)=a+b·n_tokens+c·L_context` на 8×H200 TP=8, MAPE ~3.5 %, планировщик <1 мс/шаг [VERIFIED: README] | **средний**: переносится только пара «planner+controller» (~500 строк) и наши per-slot поля; планировщик SGLang не переносим |
| Cadence (arXiv 2612.04294, Stanford: S. Gandhi, C. Kozyrakis) | статьи: Algorithm 1 (стр. 7 PDF), §3.2 ур. (2)-(4), Appendix A.2-A.4 | **алгоритм митигации**: ledger `H_r ← H_r + L_meas − A_r·L_AR(B)`; cap `H_r ≤ ε·T_r^AR + β`; slack `R_r = εT_r^AR + β − H_r`; допущенная длительность шага `τ = (1+ε)·L_AR(B) + ρ·min_q R_q`; floor «хотя бы один драфт каждому, если есть на это место»; fill по общей кривой выживания; `Track()` после верификации, `Admit()` ставит `R_r = β` [VERIFIED: PDF, текст алгоритма и доказательств] | один шаг = один батч; профиль задержки `L(B, depth, K)` снят офлайн; SGLang ragged target-verify + CUDA graphs по тирам токенов; overlap scheduling (плата за шаг переносится на шаг позже) [VERIFIED: Appendix F] | **низкий по коду, высокий по смыслу**: кода нет (см. ниже), переносить надо 4 уравнения и структуру плана |
| vLLM | `docs/features/speculative_decoding/acceptance_metrics.md`; флаг `--per-request-spec-decode-metrics summary / detailed` | **per-request метрика принятия**: в ответе `metrics.speculative_decoding` = `mean_acceptance_length`, `draft_acceptance_rate`, `acceptance_histogram` (длина `num_spec_tokens+1`), `num_spec_steps`, `num_accepted_draft_tokens`, `num_draft_tokens`, `num_verified_draft_tokens`; с `detailed` — массивы `per_step_accepted/drafted/verified` [VERIFIED: страница доков] | только `n == 1` (одна последовательность на запрос); экспериментально, схема может меняться; в стриме едет в финальном usage-чанке [VERIFIED] | **низкий**: это ровно тот набор полей, который нужен для `A_r` и гистограммы; у нас — добавить в JSONL/телеметрию |
| vLLM | `vllm/config/speculative.py` L569, L632 | `num_speculative_tokens_per_batch_size: list[tuple[int,int,int]]` (динамический SD: `[[bs_lo,bs_hi,K]]`, `K=0` = не драфтить) и `enable_adaptive_verification` с оговоркой в коде: «Currently only supported for method='dspark'» [VERIFIED: исходник] | таблица статическая, по конкурентности; для MoE+DP автоотключается [VERIFIED: docs dynamic_speculative_decoding] | **тривиальный**: таблица в конфиге; но это грубый гейт «по размеру батча», не по задержке запроса |
| vLLM | PR #62682 (open, не merged) | **механика per-request ledger в продакшн-коде**: «persistent request-level budget», GPU-`regret ledger`, переносимый через reorder батча, стриминг и preemption, FP64-накопление, регресс-тест на 2^-26 [VERIFIED: страница PR] | бюджет на **regret приближённой верификации** (lossy, меняет выход), только greedy; не про задержку | **точечный**: берём механику «состояние запроса переживает пересборку батча», не семантику |
| SGLang | issue #30263 + draft PR #30264 (закрыт ботом 05.09.2026) | **отрицательный результат про митигацию**: per-request `disable_speculative_decoding` — API-плумбинг сделан, «worker-side enforcement» намеренно не сделан; в issue разобрано, почему: драфт — состояние уровня батча, нужен либо runtime-state switch, либо homogenous-batch scheduling; под нагрузкой decode-батч содержит все running-запросы, поэтому opt-out редко образует чистый батч [VERIFIED: текст issue] | — | **0 кода, высокий урок**: per-request opt-out в движке с батч-состоянием драфта — это смена планировщика, а не флаг |
| SGLang (upstream) | `docs/references/production_metrics.md` | метрики: `sglang:time_to_first_token_seconds`, `sglang:inter_token_latency_seconds`, `sglang:request_time_per_output_token_seconds` (гистограммы), `spec_num_draft_tokens`, `spec_num_steps` — спец-метрики **агрегатные, без per-request разреза** [VERIFIED: список имён со страницы] | continuous batching; серверные счётчики | **0**: только сверка имён |
| vLLM (upstream) | `docs/design/metrics.md` | `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds` (по одному сэмплу на стрим-событие), `vllm:request_time_per_output_token_seconds` (по запросу), `vllm:request_queue_time_seconds`, `e2e_request_latency_seconds`, `request_prefill/decode_time_seconds`; спец-метрики — `spec_decode_draft_acceptance_rate`, `spec_decode_efficiency`, счётчики — **агрегатные** [VERIFIED: страница доков] | — | **0**: наш аналог — те же гистограммы на слот |
| TensorRT-LLM | `examples/prometheus_metrics.html` | `trtllm_time_to_first_token_seconds`, `trtllm_e2e_request_latency_seconds`, `trtllm_request_queue_time_seconds`, `trtllm_request_success_total`, KV-метрики; ITL/TPOT-гистограммы в этом наборе нет — TPOT/ITL считает клиент `trtllm-bench` [VERIFIED: список в примере; INFERRED: полноты списка не гарантирую — это «metrics_of_interest» примера, не референс] | — | **0** |
| SpecServe (arXiv 2503.05096), AdaServe (arXiv 2501.12162) | AdaServe-«реализация»: `SLOHR-ALY/AdaServe` (★0, Colab-прототип Qwen2.5-0.5B/1.5B, T4) [VERIFIED: репозиторий] | SLO-направленные бюджеты драфта на запрос; AdaServe — per-request deadline-бюджет верификации, его и цитирует Cadence как «ближайшее, но не ограничивает задержку» [VERIFIED: §1 Cadence] | — | **0**: прототип не воспроизводит статью (сам признаёт в Limitations) |

**Про код Cadence.** Репозитория нет: у первого автора на GitHub пять репозиториев, Cadence среди
них нет (`PACE`, `MoEvement`, `purlin`, `SoP-Template`, сайт) [VERIFIED: api.github.com/users/
Swapnil-Gandhi/repos, 2026-12-14]; в arXiv-метаданных ссылки на код нет [VERIFIED: страница abs].
Единственный опубликованный артефакт этой линии — **PACE** (предшественник, branch parallelism,
Apache-2.0, полный форк SGLang). То есть митигацию P3 придётся писать по статье, но структуру
контроллера можно взять живой из PACE.

**Главное различие движков, которое видно из таблицы.** Ни один движок не отдаёт per-request
*fairness*-метрику: vLLM отдаёт per-request **распределение принятия** (это топливо для метрики),
SGLang — только агрегаты, TensorRT-LLM — только TTFT/E2E/очередь. Ни один не считает «сколько
запросов регрессировало». Единственное место, где SLO-аттестация считается **внутри** движка, —
`PaceMetrics` исследовательского форка (`slo_met_tokens`, `requests_slo_met`) [VERIFIED].

### 1.3. Метрика, которую надо поставить у нас

Обозначения Cadence (его §3.2, Appendix A.2), в наших терминах:

```
L_AR(B)      ms одного AR-шага на батче B: один токен каждому слоту, драфтер выключен
L(B, d, K)   ms спекулятивного шага: глубина драфта d, верифицируется K строк
theta        = L(B, d, K) / L_AR(B)      относительная длительность шага (в AR-шагах)
A_r          принятая длина шага слота r (1..1+d), среднее по шагам = ema_r, который у нас уже есть
break-even   слот выигрывает <=> A_r > theta
H_r          задержка слота: H_r += L_meas - A_r * L_AR(B)     (ledger, ур. 2)
T_r^AR       AR-время слота: T_r^AR += A_r * L_AR(B)
R_r          slack: R_r = eps * T_r^AR + beta - H_r             (ур. 3)
регресс      доля слотов с A_r < theta (в терминах Cadence — regression rate)
tau          допущенная длительность шага: tau = (1+eps) * L_AR(B) + rho * min_q R_q   (ур. 4)
```

Числа Cadence, чтобы не путать режимы: SGLang-дефолт на 112 запросах в шаге даёт **+13 %**
throughput к AR и **26 %** регрессировавших запросов (29 из 112, худший — 0.60× скорости AR);
на 32 запросах не регрессирует никто, на 64 — один; break-even acceptance length растёт с
батчем: 1.22 / 1.66 / 2.31 токена на шаг для 32 / 64 / 112 [VERIFIED: §2.3 PDF]. В трейсе
(600 с, 33.8 req/s) regression rate SGL-SD = **31.4 %**, у Cadence **0.53 %**, throughput 1.30×
к AR и 1.26× к SGL-SD [VERIFIED: abstract + §4.2]. OpenReview-TLDR обещает 1.80× goodput при
0.5 % замедленных — это другая конфигурация, не противоречие [VERIFIED: сниппет страницы,
INFERRED: полный текст TLDR не открылся — OpenReview закрыт browser-check].

**Что из этого у нас уже есть, а чего нет:**

| величина | нужен источник | у нас есть |
|---|---|---|
| `A_r` (среднее) | per-slot ema принятой длины | **есть**: `lkb::ema_width`, `FLASH_LK_EMA` [VERIFIED: `src/lk_budget.h` L115+] |
| гистограмма `A_r` | счётчик по глубине принятия на слот | **нет**: только среднее (`mean_acc`), гистограммы нет |
| `L_meas` шага | два `clock` вокруг шага | **нет в движке**, есть в бенче (мс/шаг в отчётах `bench/w64`) |
| `L_AR(B)` | отдельный арм с выключенным драфтером на том же батче | **нет как поля**: мерили как отдельный арм (`off 2015.7` tasks/hour), но не на каждый шаг |
| `H_r`, `R_r` | ledger на слот | **нет** |
| регресс/p95 | сводка по слотам | **нет**; `bench/agentload.py` даёт `ttft_s` и `latency_s` на запрос на уровне задачи [VERIFIED: L80, L697, L876] |

Вывод по метрике: **новых данных нужно два числа на шаг** (`L_meas` и `A_r` по слоту), всё
остальное — арифметика. Гистограмма принятия — единственное, чего нет в телеметрии, и она же
нужна P4 (`num_verified_draft_tokens` vs `num_accepted` — прямая цена выброшенных строк).

### 1.4. Митигация: три уровня, все три уже существуют по отдельности

| уровень | кто реализовал | как выглядит у нас |
|---|---|---|
| **1. Грубый гейт по загрузке** | vLLM Dynamic SD: `[[bs_lo,bs_hi,K]]`, `K=0` выше порога [VERIFIED] | `FLASH_DFLASH_ADAPT` / `ema_width` с `wmin=0`; 3 строки конфига |
| **2. Кэп на задержку запроса** | Cadence (алгоритм), PACE (код, но branch parallelism) | **нет**; место — выбор `hi`/`lmax` в `alloc_rows`, т.е. гейт на `τ` |
| **3. Floor + fill по ценности** | Cadence floor «каждому первый драфт»; vLLM AV — глобальный бюджет по survival; у нас — `alloc_rows` (водопад по `p^j`) [VERIFIED: `src/lk_budget.h` L303+] | **есть**: `alloc_rows` — это ровно «floor (base = kb+1) + fill по ценности», только ценность своя на сегмент, а не общая кривая |

То есть **P3 — это не новый движок и не новый бюджет, а гейт `τ` поверх уже принятого решения**
`alloc_rows`: если профилированная длительность лучшего плана `> τ`, откатываемся к плану
поменьше (вплоть до AR-шага: `d=0`), где `τ` считается из минимального slack по слотам. Всё
остальное (floor, fill, единица бюджета — строка) у нас уже есть и работает (+22.6 %).

Ключевая тонкость, которой нет ни у Cadence, ни у PACE: **у нас PP2, и `L_meas` — это две
стадии плюс линк**. У Cadence `L_AR` — AR-шаг того же батча на том же ранге; у нас AR-шаг
тоже проходит через обе стадии (пустой verify), значит `θ` считается честно, но профиль
`L(B, d, K)` нужен **постадийный**: узкое место может быть на стадии 1, а строки добавляют
работу на обеих. Это INFERRED-риск, а не факт: у нас уже есть замер, что больше строк не всегда
быстрее (`hi 12/lmax 8` → 660.6 tok/s; `hi 12/lmax 16` → 614.4 при 68 > 64 строк, `flash_seq.cu`
L341-348) — то есть `θ` растёт с K, и гейт `τ` имеет что ограничивать [VERIFIED: `docs/W64.md` §5].

### 1.5. Что берём

1. **Ledger и cap из Cadence** (Algorithm 1, ур. 2-4) — как есть, в `lkb`: два поля на слот
   (`H`, `T_ar`) плюс `slack`, обновление после шага по измеренной длительности. Это ~40 строк
   чистой арифметики, тестируется как `alloc_rows` — юнит-тестом на последовательности шагов.
2. **Метрика из vLLM per-request acceptance** — набор полей (`mean_acceptance_length`,
   `acceptance_histogram`, `num_verified_draft_tokens`) как образец того, что писать в наш JSONL
   на слот. Не тащить формат, взять состав полей.
3. **Структуру контроллера из PACE** (`planner.py` L199-200: `budget = t0 + rho*max(0, min_slack -
   t0)`; `controller.py`: `plan_and_apply` до `prepare_for_decode`, `record_observation` после) —
   как скелет: у нас точка входа — то же место, где сейчас выбирается ширина (`flash_pp.cpp`
   L1181-1220, `FLASH_PPB_EVROWS`), и `rho` как единственный новый knob.
4. **Механику per-request состояния из vLLM #62682** — «состояние запроса переживает reorder
   батча, стриминг и preemption» — у нас это дешевле: слот живёт весь запуск, а строки едут в
   `alloc_rows` без пересборки (наше преимущество, см. §1.6).

### 1.6. Что не берём

- **SGLang per-request opt-out (#30263)** — закрыт ботом, enforcement не сделан, и в issue
  объяснено, почему: при батч-состоянии драфта нужен homogenous-batch scheduling. У нас
  opt-out **не нужен**: строка — это элемент бюджета `alloc_rows`, «не драфтить слоту» = не
  дать ему строк сверх anchor. INFERRED: это делает нашу митигацию дешевле, чем в SGLang и
  vLLM, где отказ от SD — смена формы батча.
- **vLLM Dynamic SD как единственная митигация** — таблица по `bs` не видит задержку слота;
  оставляем только как аварийный `K=0`.
- **SGLang adaptive (per-BS EMA тиры)** — это уже наш `ema_width`, дубль.
- **TensorRT-LLM метрики** — нечего взять (нет ITL-гистограммы в шипнутом наборе).
- **AdaServe-прототип** — Colab-игрушка, 0★, сама признаёт, что SD была медленнее baseline.
- **Семантику budgeted ASD (#62682)** — она lossy (меняет выход), нам нельзя: паритет текста
  у нас гейт (`parity.py`), а не пожелание.

### 1.7. Риск P3 (честно)

- **У нас 4 слота, а не 112 запросов.** Внешний эффект спекуляции по построению мал: break-even
  acceptance length при BS=32 у Cadence 1.22, у нас средняя принятая длина на слот выше. Значит
  **сначала мерить regression rate на c=4**, и если он < 5 %, P3 остаётся метрикой (даже если
  механизм готов) — это законный исход, а не провал. INFERRED.
- **`L_AR(B)` нельзя взять из теории** — нужен арм с выключенным драфтером на том же батче в том
  же прогоне (у нас есть `off`-арм, но не покадрово). Иначе `θ` будет смещён.
- **Overshoot на хосте.** У Cadence хост-столы дают выбросы ~20.5 мс и ломают условие на 0.18 %
  шагов [VERIFIED: Appendix A.3]. У нас линк 3.0 x4 добавляет джиттер, поэтому `ρ` должен быть
  меньше их 0.8 (INFERRED) и нужен резерв, иначе slack уходит в минус и τ падает ниже AR-шага.
- **Profile bias.** У Cadence ошибка профиля двигает ledger на <0.03 % [VERIFIED: D.9]; у нас
  профиль постадийный и зависит от формы экспертов, поэтому bias будет больше — ledger надо
  сверять с измеренным временем шага, а не с профилем (у них есть оба варианта, «profiled ledger»
  и «measured», см. D.9 — берём measured).

---

## 2. P4 — EVROWS v2: строка, которую выбросили, всё равно оплачивает проход

### 2.1. Что именно ищем

Адаптивную ширину верификации, которая в **знаменателе** держит стоимость выброшенной строки,
а не только ожидаемую ценность принятой. Синонимы поиска: verify width, draft length scheduling,
adaptive speculation budget, lossy pipeline simulation.

### 2.2. Найденные реализации

| repo | file | what | assumption | port cost |
|---|---|---|---|---|
| `Niko1221/Strata` | `engine/include/strata/spec/controller.hpp` (73 стр.); `engine/src/spec/controller.cpp` (73 стр.); `engine/include/strata/spec/draft_policy.hpp` | **самая близкая реализация**: `CostModel::step_ms(k)` = `dense_ms*dense_ratio[n-1] + (1-hit_rate)*cpu_all_miss_ms*U(n)*(1+extra_use_cost*(n/U(n)-1)) + sync_ms + k*draft_ms`, где `n=k+1`; `Controller::choose()` максимизирует `E[tokens]/step_ms(k)` по `{none, lookup k, MTP k}` с отказом от спекуляции, если выигрыш < `min_gain` (5 %); `observe()` — EMA по позициям + защита от «непроверенных позиций» (L52-73) [VERIFIED: клонировал, читал] | **одно устройство**, MoE с CPU-оффлоадом экспертов (наш случай — другое: эксперты в VRAM, стоимость = union × полоса); `K_MAX=8`; cost table снята офлайн 23.09; **нет PP** | **средний**: переносится целевая функция и `step_ms`, но таблицу коэффициентов надо снимать на нашей форме; код на 73 строки, наш аналог `alloc_rows` — такая же чистая функция с юнит-тестом |
| `leyten/shard` | `engines/deepseek_v4/v4_pipe_sim.py` (1021 стр., pure-stdlib DES, `--validate`); `research/v4_fill_sim.py` (136 стр.); `research/v4_pipe_efficiency.py`; `docs/V4_PIPELINE_EFFICIENCY.md`; `docs/V4_FILL_ECONOMICS.md` | **DES, в котором отменённый кадр стоит полного прохода стадии**: `Stage` — один сервер без внутренней конкурентности, поэтому «a cancelled frame still costs the ring full service» (docstring L1-45); метрики прогона `f/t` (frames per token committed = 2.06), `Fbar` (средняя глубина в полёте), `stale`; вывод «9 % fill + 54 % waste», 46-54 % посчитанных кадров выбрасывается [VERIFIED: код и доки]; `v4_fill_sim.py` считает `f/t`, `Fbar`, `stale` и tok/s по армам floor/block [VERIFIED]; `V4_FILL_ECONOMICS.md`: floor=5 +9..18 %, k=10 при `q_deep=0` (нулевая польза) всё равно **+4..9 %**, потому что ring fill-bound [VERIFIED: §1-3] | **6-стадийное кольцо** через интернет, глубина — блоки по 5 кадров; на стадии один сервер; батча между запросами нет (одна цепочка на запрос); калибровка по 2 throughput и 4 предсказанным счётчикам [VERIFIED: docstring VALIDATION] | **средний**: нужен скелет `Stage/Frame/queue` (~200 строк) и метрика `f/t`; калибровка — наша, по нашему профилю стадий |
| vLLM | `docs/features/speculative_decoding/adaptive_verification.md`; `vllm/config/speculative.py` L632 | **продакшн-реализация бюджета из стоимости**: слоты `(request, position)` ранжируются по survival probability, набираются до **глобального** бюджета; бюджет берётся из cost model, **профилированной на старте** (`VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN`, дефолт 8192), максимизируя ожидаемые принятые токены/с; «**Not supported with … pipeline parallelism** (cost curves and confidences exist only on the last rank)», нужны full cudagraphs, запрещён с LoRA [VERIFIED: страница доков]; в конфиге — «Currently only supported for method='dspark'» [VERIFIED: исходник] | одно-ранговые cost-кривые; cudagraph-профилирование; confidence head DSpark или логистический оценщик из логитов драфтера | **низкий, почти нулевой**: под PP не работает по построению; механика «глобальный бюджет по чужим запросам» противоречит нашему бюджету на группу |
| vLLM | `docs/features/speculative_decoding/acceptance_metrics.md` (`num_verified_draft_tokens`, `per_step_verified`) | **измерительный примитив для P4**: `num_draft_tokens ≥ num_verified_draft_tokens ≥ num_accepted_draft_tokens` — то есть «сколько строк проверили» отделено от «сколько приняли»; с `detailed` — по шагам [VERIFIED] | `n==1` | **0**: это ровно `rows_verified` / `rows_accepted` в нашей телеметрии, которых сейчас нет (есть `mean_acc`, `rows_obs`) |
| SGLang | `docs/advanced_features/adaptive_speculative_decoding.md` (путь `python/sglang/srt/speculative/adaptive_spec_params.py` — из `docs/REFS.md`, сам файл не открывал) | тиры `speculative_num_steps` на диапазон BS, независимые EMA на диапазон, гистерезис/warmup, предсобранные CUDA-graph состояния (`SpecRuntimeState`), переключение после раунда; в доке прямо сказано: «At high batch sizes the cost of each wasted draft step is multiplied across all sequences, so the optimal step count is often lower» [VERIFIED: доки] | BS-диапазоны; **стоимость не моделируется**, только EMA принятия | **0**: это наш `ema_width`/`FLASH_LK_EMA` (уже измерен как «не лучше фиксированных 16/31», `PLAN-STATUS` 2.6) |
| SGLang | `tools/sglang-simulator` (док `advanced_features/sglang_simulator.md`) | симулятор **планировщика**: переиспользует scheduler/request lifecycle/KV-cache, forward заменён latency predictor; метрики TTFT/TPOT/ITL; предикторы AISimulate/ML/replay [VERIFIED: доки] | моделирует обслуживание, **не ширину верификации**: в доке про спекуляцию нет ни слова [VERIFIED: grep] | **0 для P4** (можно взять идею «scheduler + predictor», но у нас уже есть бенч-харнесс) |
| CoRe-Draft (arXiv 2612.06332, 05.11.2026) | статьи (кода не нашёл) | **та же постановка, что EVROWS v2**: «draft-length selection is a batch-level cost-reward tradeoff»; на каждой итерации оценивает задержку **каждого кандидатного batch-action** по признакам нагрузки и ожидаемый прогресс по вероятностям драфтера, затем решает **fractional optimization**, выбирая длины драфта всем активным запросам сразу (и объём верификации, и его раздачу); +12.2-44.6 % к фиксированным 16 токенам при BS=32 [VERIFIED: abstract] | батч как единица решения; cost model по признакам нагрузки; нет PP | **низкий как код (его нет), высокий как математика**: формулировка «дробная задача» = наш водопад, но со стоимостью в знаменателе |
| TETRIS (arXiv 2502.15197) | статья | оптимальный **отбор** драфт-токенов на батч, чтобы меньше отвергали (не длина, а выбор) [VERIFIED: abstract] | батч, один верификационный проход | **низкий**: правило отбора, не бюджет |

**Чего в природе нет (проверено):** ни одного открытого кода, который считает оптимальную ширину
верификации **под 2-стадийный PP**; vLLM AV под PP запрещён, Strata — одно устройство, shard —
6 стадий, но один запрос без батча. Наш случай (PP2 + 4 слота + общий бюджет 64 строки) не
покрыт ни одним из них.

### 2.3. Формула EVROWS v2 (что меняется в `alloc_rows`)

Сейчас (`src/lk_budget.h` L303+): максимизируем **сумму ценности** при жёстком `MAXM`; стоимость
строки не входит, потому что бюджет фиксирован. Отсюда два слепых пятна: (а) при насыщенной
стадии лишняя строка удлиняет проход **всем** слотам, (б) отказ строки оплачен, но в целевой
функции не виден.

```
// EVROWS v2: ценность на миллисекунду вместо ценности на строку
//
//   maximize   sum_s E_s(rows_s) / T(sum_s rows_s)
//   s.t.       sum_s rows_s <= MAXM,   rows_s >= floor (anchor + 1 первый драфт),
//              rows_s <= room_s (match/ceiling)
//
// E_s(r)  = ожидаемые принятые строки слота s: сумма p_s^j по j (наш p^j, как в alloc_rows);
// T(r)    = измеренная длительность шага из r строк: T(r) = T0 + a*r + b*union(r) + c*link(r);
//           T0 — проход стадии без лишних строк, union(r) — рост объединения экспертов,
//           link(r) — байты активаций через PP-границу (наш линк 3.0 x4).
//
// Когда стадия не насыщена (fill-bound), T(r) ~ const => v2 сводится к текущему alloc_rows.
// Когда насыщена, у v2 появляется причина НЕ добирать строки до MAXM — то, чего сейчас нет.
```

Опорные числа для калибровки `T(r)` **из наших же замеров** (не из чужих):

- тот же бюджет 64 строки на 4 слотах: 40.8 принятых токенов за 34.5 мс против 7.6 за 37.8 мс —
  то есть при разной раздаче время почти одно, а принятие разное в 5 раз [VERIFIED: `docs/W64.md` §5];
- предельная строка добавляет **7.27 эксперта** на 3 строках и **1.05** на 64 — стоимость строки
  **падает** с шириной, а не растёт [VERIFIED: там же];
- 4-слотовый арм: 660.6 tok/s при `hi 12 / lmax 8` против 614.4 при `hi 12 / lmax 16` — наверху
  диапазона лишние строки уже стоят времени [VERIFIED: `flash_seq.cu` L341-348, цит. по W64 §5].

Из этих трёх чисел следует главное: **`T(r)` у нас не константа и не линейна**, её надо снять
сеткой (8/16/32/44/64 строки × 2 стадии × 2 уровня занятости) и зафиксировать как таблицу, как
это делает Strata (`dense_ratio`, `distinct_ratio`) и vLLM AV (`VLLM_ADAPTIVE_VERIFICATION_PROFILE_
CONTEXT_LEN`). Без этой таблицы v2 — гадание.

### 2.4. Что берём

1. **Целевую функцию и `step_ms` из Strata** (`controller.cpp` L8-20) — как формулу, не как код:
   у нас `union(r)` меряется (наши 7.27/1.05 эксперта на строку), а `dense_ratio`/`distinct_ratio`
   заменяются нашей кривой. Плюс их `min_gain` (5 %) — дешёвый способ не включать спекуляцию,
   когда она не окупается: это и есть «P3-митигация» на уровне одного слота.
2. **Метрику `f/t` из shard** (`v4_fill_sim.py`) — «строк проверено на принятый токен». У нас
   считается из `rows_obs` и принятых токенов; это прямой индикатор, что бюджет тратится зря, и
   вход для решения v2. Плюс их `--validate`: DES считается правильным, только если предсказывает
   **структурные** счётчики (in-flight depth, stale), а не только tok/s — у нас аналог:
   предсказать 4 счётчика (строки/шаг, принято/шаг, эксперты/шаг, мс/шаг) на трёх ширинах.
3. **Различение «fill-bound vs binding» из `V4_FILL_ECONOMICS.md`** — это и есть ответ на вопрос
   «когда выброшенная строка бесплатна»: их k=10 при `q_deep=0` даёт +4..9 %, потому что ring
   fill-bound. Для нас это критерий включения v2: **если стадия недогружена, v2 не нужен**.
4. **`num_verified_draft_tokens` vs `num_accepted` из vLLM** — схема телеметрии: две строки в
   JSONL на шаг (`verified`, `accepted`), из них всё остальное.

### 2.5. Что не берём

- **vLLM Adaptive Verification как механизм** — под PP не поддерживается по построению
  (cost-кривые и confidence только на последнем ранге), плюс требует full cudagraphs и только
  `dspark` в конфиге. Берём идею «профилированная cost-кривая → бюджет», не код.
  Отдельно: их бюджет **глобальный по запросам**, у нас бюджет на группу — это разные задачи:
  у них один бэкенд на все запросы, у нас 2 стадии и 4 слота в одной группе.
- **SGLang adaptive тиры** — EMA без стоимости, у нас уже есть и измерен как невыигрышный.
- **SGLang Simulator** — симулирует планировщик, не ширину верификации; для P4 пусто.
- **`draft_policy.hpp` (Strata)** — политика выбора lookup-vs-MTP по времени цепочки; нам сейчас
  не нужно (у нас выбор драфтера не стоит на критическом пути), но их тест-стража стоит
  скопировать: «планировщик не должен учиться на розыгрышах, которые сам выбирает, включая
  выброшенный lookahead» [VERIFIED: `spec_admission_test.cpp` L85-95] — это ровно наш класс багов
  (калибровка на пустых dummy-токенах, `DEAD-ENDS.md`).
- **6-стадийное кольцо shard как есть** — у нас 2 стадии и линк 3.0 x4, а не интернет; берём скелет
  DES, не топологию.

### 2.6. Риск P4 (честно)

- **Ожидание +0-10 % реалистично и, возможно, ближе к 0.** У нас уже есть замер, что при том же
  бюджете время шага почти не зависит от раздачи (34.5 против 37.8 мс при разном принятии), т.е.
  в измеренном диапазоне `T(r)` почти плоская, и v2 вырождается в текущий EVROWS. Прирост может
  появиться только на верху диапазона (44-64 строки), где мы уже видели проигрыш 614.4 против
  660.6 tok/s [VERIFIED: W64 §5]. Это же и есть stop-rule из плана: «не бьёт текущий EVROWS на
  c=4» — вероятность этого высокая, и её надо принять заранее.
- **Наш externality тяжелее их.** Строка едет через PP-границу: байты активаций на выброшенную
  строку — это реальный трафик по 3.0 x4, которого нет ни у Strata (одно устройство), ни у vLLM
  AV (один ранг). В shard это есть (`send_ms` на стадию, «87.71 ms of its budget is send()»),
  поэтому их модель ближе к нам, чем Strata, — но калибровать всё равно по нашему линку.
- **Стоимость экспертов у нас падает с шириной** (7.27 → 1.05 на строку), поэтому наивная
  линейная `T(r) = T0 + a*r` даст неверный знак на широком конце. Нужна таблица, не формула.
- **Два этажа допущений.** v2 опирается на профиль `T(r)` и на профиль `p^j`; ошибка в любом
  делает «оптимум» хуже текущего правила. У Cadence профиль ошибался на <0.03 % по ledger —
  у нас оснований на такую точность нет (PP + разные эксперты на стадиях), поэтому v2 нужно
  включать только с fallback на текущий `alloc_rows` при выходе за профиль.

---

## 3. Сводка: что писать с нуля (и почему это мало)

| пункт | есть | пишем сами | объём |
|---|---|---|---|
| P3 | алгоритм (Cadence), скелет контроллера (PACE), состав per-request метрик (vLLM), floor+fill (наш `alloc_rows`) | per-slot ledger `H_r/T_r^AR/R_r`; гейт `τ` перед выбором ширины; постадийный профиль `L(B,d,K)`; paired AB/BA прогон per-request | ~150-250 строк + 1 арм; профиль — измерение, не код |
| P4 | целевая функция с cost-моделью (Strata), DES со стоимостью кадра (shard), профилирование бюджета (vLLM AV, но не под PP), математика batch-level (CoRe-Draft) | `T(rows)` таблица на нашей форме; переход `value/row → value/ms`; телеметрия `verified/accepted/rows`; DES на 2 стадии для проверки знака | ~200 строк + сетка замеров |

Чего **не** надо писать: движок, планировщик, формат бюджета, механизм раздачи строк по ценности.
Оба пункта — это **надстройка над уже принятым решением** (`alloc_rows`), а не замена.

---

## 4. Проверки, которые я не сделал

- Не запускал ничего на картах (запрет задачи) — все числа о поведении нашей формы взяты из
  `docs/W64.md` §5 и `PLAN-STATUS`, т.е. VERIFIED по нашим документам, но не перемерены.
- Не открыл полный текст OpenReview-TLDR Cadence (browser-check) — число «1.80× goodput, 0.5 %
  замедленных» взято из сниппета, помечено как таковое.
- Полный список метрик TensorRT-LLM не сверял с референсом (страница `reference/metrics` — 404);
  вывод «нет ITL-гистограммы» — по списку в примере, помечено INFERRED.
- Не искал код CoRe-Draft и Tetris дальше GitHub-search (rate limit исчерпан); считаю, что
  публичного кода нет — INFERRED, а не VERIFIED.
- PACE тесты и e2e не запускал; оценка «<1 мс/шаг, MAPE 3.5 %» — из README, VERIFIED как текст.

## 5. Как перепроверить

```bash
# Cadence: алгоритм и числа
curl -sL https://arxiv.org/pdf/2612.04294 -o /tmp/cadence.pdf && pdftotext -layout /tmp/cadence.pdf - | sed -n '388,480p'   # §3.2, ур. 2-4
pdftotext -layout /tmp/cadence.pdf - | grep -n 'Algorithm 1' ; pdftotext -layout /tmp/cadence.pdf - | sed -n '3496,3545p'  # Appendix F: SGLang-реализация

# PACE: контроллер, бюджет, метрики
git clone --filter=blob:none --depth 1 https://github.com/Swapnil-Gandhi/PACE /tmp/PACE
cd /tmp/PACE && git sparse-checkout set sglang/python/sglang/srt/managers/pace sglang/test/srt/pace && git checkout HEAD
sed -n '190,215p' sglang/python/sglang/srt/managers/pace/planner.py          # budget = t0 + rho*max(0, min_slack - t0)
sed -n '1,70p'   sglang/python/sglang/srt/managers/pace/metrics.py          # slo_met_tokens, requests_slo_met

# Strata: cost model + выбор ширины
git clone --filter=blob:none --depth 1 https://github.com/Niko1221/Strata /tmp/Strata
cd /tmp/Strata && git sparse-checkout set engine/include/strata/spec engine/src/spec engine/src/core && git checkout HEAD
sed -n '1,73p' engine/src/spec/controller.cpp     # step_ms(k), choose(), observe()

# shard: DES со стоимостью выброшенного кадра
git clone --filter=blob:none --depth 1 https://github.com/leyten/shard /tmp/shard
cd /tmp/shard && git sparse-checkout set engines/deepseek_v4 research docs && git checkout HEAD
python3 engines/deepseek_v4/v4_pipe_sim.py --validate
grep -n '46-54\|46–54\|2.06\|discard' docs/V4_PIPELINE_EFFICIENCY.md ; sed -n '1,60p' docs/V4_FILL_ECONOMICS.md

# vLLM: per-request acceptance + adaptive verification
curl -s https://docs.vllm.ai/en/stable/features/speculative_decoding/acceptance_metrics/ | grep -o 'num_verified_draft_tokens' | head -1
curl -s https://docs.vllm.ai/en/stable/features/speculative_decoding/adaptive_verification/ | grep -o 'Not supported with [^<]*' | head -2

# SGLang: метрики и адаптив
curl -s https://docs.sglang.io/docs/references/production_metrics | grep -oE 'sglang:[a-z_]+' | sort -u
curl -s https://docs.sglang.io/docs/advanced_features/adaptive_speculative_decoding.md | sed -n '1,60p'
```

---

*Состояние на 2026-12-14. Проверять заново: PACE (push 2026-11-01), Strata (релиз v0.2.28),
shard (push 2026-10-28), vLLM (main, docs 2026-11-07 для AV), SGLang (docs 2026-12-10).*
