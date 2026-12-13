# NOVELTY: что из шести идей уже занято (снимок 2026-12-14)

> **Метод.** GitHub REST через `gh api`: `search/issues` (issues+PR), `search/code` (default branch), `repos/*/pulls|issues/{n}` (state, `merged_at`, даты, тело); arXiv API (`id_list`, `search_query`); официальные docs SGLang/vLLM/llama.cpp/genai-perf. Дата в каждой строке — дата публикации PR/issue/препринта по API, не дата просмотра. Метки: **merged** — влито в main; **open** — PR/issue открыт; **closed** — закрыт без merge; **paper** — препринт/публикация. Docker, GPU-замеры и правки кода не использовались: только чтение API, docs и тел PR.

> **Главный вывод.** Ни одна из шести идей не является полностью новой. Пять — PARTIAL с узким остатком, одна (№3, expert-union) — ALREADY DONE в опубликованной работе. Единственная ось, которую никто не занял, — бюджет строк на стадию PP (идеи 1 и 2): vLLM явно документирует, что adaptive verification несовместим с pipeline parallelism, а SGLang релеит один tier на весь батч. Это и есть самая ценная необъявленная позиция.

## 0. Сводка

| # | Идея (как заявлена) | Вердикт | Ближайший prior art | Дата | Чего не хватает для новизны |
|---|---|---|---|---|---|
| 1 | Adaptive verify width по EMA accepted length, на хосте, под PP | **PARTIAL** | SGLang #41801 — adaptive spec decoding с PP: EMA-политика выбирается на последней стадии и релеится с microbatch'ем; бенч TP2 x PP2, NEXTN | 2026-09-30 | ширина для ngram/словарных и DFlash-драфтеров под PP; per-segment rows вместо одного tier на батч |
| 2 | Batch-aware бюджет строк по ожидаемой цене вместо равной доли | **PARTIAL** | vLLM Adaptive Verification: слоты (request, position) соревнуются за глобальный бюджет по survival-probability; AngelSpec/DFly — verification as a shared batch-level resource; LoopSeer — allocates slots globally across requests by survival score | 2026-07-28 / 2026-12-07 | аллокация между стадиями PP одного launch (у стадий разная цена строки); water-filling как формулировка |
| 3 | Expert-union-aware выбор драфтов/строк | **ALREADY DONE** | EcoSpec (arXiv:2607.12696): выбор драфт-путей по предсказанной предельной стоимости активации экспертов и переиспользованию уже покрытых экспертов; EVICT (arXiv:2605.00342); AcceptMoE (arXiv:2608.02989); MoE-Spec (arXiv:2602.16052) | 2026-07-14 | остаётся только кросс-запросное объединение в одном launch — это расширение, а не идея |
| 4 | Блочный драфтер, чей per-step host-протокол идёт вне CUDA-графа на последней стадии PP | **PARTIAL** | SGLang docs: Draft execution stays eager; eligible target verify batches can use CUDA graphs; SGLang #51697 — keep CPU PLAN/COMMIT and selector work outside draft capture; vLLM #50514 — драфтер только на последней стадии PP | 2026-11-20 / 2026-09-05 | PP-последняя стадия без доставки tap hidden states (у нас их нет по построению) как задокументированный режим, а не как WIP |
| 5 | Словарные/корпусные lookup-драфты в широком шаге под PP | **PARTIAL** | SGLang NGRAM: внешний корпус (#22203, merged), PP через pp_proxy_tensors (код ngram_worker.py); vLLM #60615 — ngram-lookup поверх MTP; llama.cpp -lcs/--lookup-cache-static | 2026-04-07 / 2026-10-08 | словарь и MTP в одном широком (64 строки) шаге, батч больше 1, под PP |
| 6 | Детерминированный judge-free harness: solved tasks/hour + time-to-correct | **PARTIAL** | milabench (mila-iqia) benchserve/swebench.py: SWE-bench Verified через официальный harness, solved_per_hour, agent_hours, agent time per solved task; Hibana (arXiv:2611.10469) — agentic tasks per hour | 2026-11 / 2026-11-07 | подключение такого harness как A/B спек-декодинга при фиксированной корректности (движки меряют только SLO-goodput) |

---

## 1. Идея 1 — адаптивная ширина по EMA принятой длины, на хосте, под PP

**Что мы утверждаем.** Ширина верификации (число строк) выбирается на хосте по EMA фактической accepted length; решение должно работать в PP-движке, где accept length известен только на последней стадии, а все стадии должны верифицировать одним и тем же числом строк.

| Prior art | Тип / дата | Что делает | Пересечение с нами |
|---|---|---|---|
| [sgl-project/sglang#21599](https://github.com/sgl-project/sglang/pull/21599) | merged, 2026-04-20 | EMA-политика speculative_num_steps + пул SpecRuntimeState (графы и бэкенды на tier); замеры transition-workload | Базовая EMA-адаптивность на хосте — уже в main |
| [SGLang docs: Adaptive Speculative Decoding](https://docs.sglang.io/docs/advanced_features/adaptive_speculative_decoding) | docs, актуально на 2026-12 | target_steps = clamp(round(ema_accept_len)+1); независимые EMA на диапазоны BS; переключение tier после verify; только EAGLE/EAGLE3, topk=1 | Формула, которую мы считали своей, — это их дефолт |
| [sgl-project/sglang#41801](https://github.com/sgl-project/sglang/pull/41801) | **open**, 2026-09-30, 17 файлов +929/-75 | Adaptive spec decoding под PP: конфигурация становится частью состояния microbatch'а, последняя стадия выбирает следующий state перед drafting'ом, все стадии получают её через relay; TP2 x PP2, GLM-4.7-FP8, NEXTN, 74.1 -> 83.6 tok/s | ~80 % идеи 1 уже написано (и это открытый PR, не merged) |
| [sgl-project/sglang#23629](https://github.com/sgl-project/sglang/pull/23629) | closed без merge, 2026-04-24 | [4/N] adaptive spec support ngram | Попытка распространить адаптивность на NGRAM — закрыта |
| [sgl-project/sglang#24596](https://github.com/sgl-project/sglang/pull/24596) | closed без merge (создан 2026-05-07, закрыт 2026-09-14) | Adaptive verify length для DFlash: всегда 16 кандидатов, к таргету уходят первые effective_verify_len (4/8/12/16) | Ровно адаптивная ширина для блочного драфтера — не влито |
| [sgl-project/sglang#55442](https://github.com/sgl-project/sglang/pull/55442) | open, 2026-12-04, +3007/-167 | D-cut для DFlashWorkerV2: SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS, прямоугольный [bs, K_batch], training-free, strictly distribution-lossless | Свежая (декабрь) реализация той же идеи для DFlash |
| [sgl-project/sglang#56294](https://github.com/sgl-project/sglang/pull/56294) | open, 2026-12-08 | Политика по распределению accept-length по запросам вместо среднего по батчу | Наш EMA по слоту — это их следующий шаг |
| [sgl-project/sglang#28045](https://github.com/sgl-project/sglang/pull/28045), [#31716](https://github.com/sgl-project/sglang/pull/31716) | open, 2026-06-12 / 2026-07-19 | Throughput-aware политика (профиль цены draft/verify/extend на старте) и context-aware routing | Cost-aware альтернативы EMA |
| [vLLM docs: Adaptive Verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) | docs, актуально на 2026-12 | Per-step бюджет по survival probability; явно: Not supported with pipeline parallelism (cost curves and confidences exist only on the last rank); нужны полные CUDA-графы | Прямая фиксация, что под PP этого нет — наша щель |
| [vLLM#47131](https://github.com/vllm-project/vllm/pull/47131), [arXiv:2607.14647](https://arxiv.org/abs/2607.14647) | open, 2026-06-30 / paper 2026-07-16 | D-cut: адаптивное усечение глубины верификации, совместный выбор по батчу | Адаптивная ширина для параллельных драфтеров |
| [arXiv:2609.37532 DScale](https://arxiv.org/abs/2609.37532) | paper, 2026-09-29 | Adaptive verification для block-diffusion: DVL-аллокация, fixed-address workspaces, переиспользование графов при меняющихся границах | Блочный драфтер + адаптивная ширина + graph reuse, без PP |
| [arXiv:2611.04055 HybridSpec](https://arxiv.org/abs/2611.04055) | paper, 2026-11-02 | Выбор verification length на GPU по draft-side acceptance и измеренной латентности; GDN+MoE (Qwen3.6-35B-A3B + DFlash), +71 % времени verify от длины 4 к 16 | Наш класс модели (GDN+MoE+DFlash) — уже опубликован |

**Вердикт: PARTIAL.** Общий механизм (host-side EMA, переключение tier, CUDA-графы на tier) влит в SGLang в апреле 2026; PP-версия — открытый PR #41801 (сентябрь), где решение принимает последняя стадия и релеит конфигурацию. Чего нет ни у кого: (а) ширины **для ngram/словарных и DFlash-драфтеров под PP** (SGLang #23629 и #24596 закрыты без merge, #55442 — только DFlash и только TP); (б) **per-segment rows**: у SGLang одна конфигурация на батч, у нас — строки на сегмент и общий жёсткий бюджет launch. Точная новизна: *хост-EMA, которая задаёт число строк каждому сегменту PP-конвейера, а не один tier всему батчу*.

## 2. Идея 2 — batch-aware бюджет строк по ожидаемой цене вместо равной доли

**Что мы утверждаем.** Фиксированный бюджет строк одного launch делится между сегментами не поровну, а пропорционально ожидаемой ценности (match length x acceptance), то есть задача похожа на water-filling по предельной цене строки.

| Prior art | Тип / дата | Что делает | Пересечение |
|---|---|---|---|
| [vLLM docs: Adaptive Verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) | docs, 2026-12 | Каждый слот (request, position) скорится по survival probability; слоты допускаются до исчерпания глобального бюджета; слоты конкурируют между запросами: позиция 5 уверенного запроса может обогнать позицию 1 сомнительного | Это буквально аллокация фиксированного бюджета строк по EV, а не поровну — уже shipped (кроме PP) |
| [arXiv:2607.25852 AngelSpec](https://arxiv.org/abs/2607.25852) + [vLLM docs DFly](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/dfly.md) | paper 2026-07-28, docs 2026-12 | DFly трактует верификацию как shared batch-level resource: перераспределяет вычисления к уверенным префиксам между запросами и комбинирует ожидаемую полезность с профилем цены | Идея 2 целиком, в продакшн-качестве |
| [arXiv:2612.10513 LoopSeer](https://arxiv.org/abs/2612.10513) | paper, 2026-12-07 | Фиксирует бюджет под железо и allocates slots globally across requests by survival score; учитывает стоимость загрузки экспертов | Идея 2 + MoE-стоимость |
| [arXiv:2611.13442 ForeSpark](https://arxiv.org/abs/2611.13442) | paper, 2026-11-10 | Совместная аллокация draft- и verify-бюджета по каждому запросу, глобальный sort, goodput = accepted tokens/s; на vLLM, +1.77x над DSpark | Бюджет по запросам; PP не рассматривается |
| [arXiv:2607.14647 D-cut](https://arxiv.org/abs/2607.14647) + [vLLM#47131](https://github.com/vllm-project/vllm/pull/47131) | paper 2026-07-16 / PR 2026-06-30 | Выбор драфт-токенов совместно по батчу, концентрация бюджета верификации | Батч-уровневая аллокация |
| [arXiv:2611.23463 FACT](https://arxiv.org/abs/2611.23463) | paper, 2026-11-17 | fixed 256-node budget; замена статической аллокации на confidence-guided (1.46x -> 2.02x на HumanEval) | Fixed-budget allocation, но по узлам дерева |
| [vLLM#62682](https://github.com/vllm-project/vllm/pull/62682) | open, 2026-10-20 | Budgeted ASD: пер-запросный regret-бюджет для greedy-верификации | Бюджет на запрос, не на стадию |

**Вердикт: PARTIAL.** Остаток узкий, но реальный: во всех работах бюджет делится **между запросами внутри одной стадии**. Никто не делит его **между стадиями PP одного launch**, где строка на стадии 0 и на стадии 1 стоит по-разному (у нас — асимметричные PCIe 3.0 x4 и 4.0 x16 плюс жёсткие 64 строки на launch). vLLM AV при PP прямо запрещён; SGLang #41801 релеит один tier на все стадии. Термин water-filling в коде vLLM и SGLang не встречается вовсе (search/code: water_fill — 0, row budget — 0).

## 3. Идея 3 — expert-union-aware выбор драфтов и строк

**Что мы утверждаем.** Выбирать, какие драфты и строки верифицировать, так, чтобы объединение затронутых MoE-экспертов по батчу оставалось малым.

| Prior art | Тип / дата | Что делает | Пересечение |
|---|---|---|---|
| [arXiv:2607.12696 EcoSpec](https://arxiv.org/abs/2607.12696) | paper, 2026-07-14 | Выбор драфт-токенов определяет union экспертов при верификации; EcoSpec включает предсказанную предельную стоимость активации экспертов в выбор драфтов и предпочитает пути, переиспользующие уже покрытых экспертов | Идея 3 дословно: выбор драфтов по приросту union |
| [arXiv:2605.00342 EVICT](https://arxiv.org/abs/2605.00342) + [ACL Findings 2026](https://aclanthology.org/2026.findings-emnlp.380.pdf) | paper, 2026-05-01 | Усечение драфт-дерева по benefit/cost; мотивация — рост числа ветвей расширяет union активированных экспертов; 2.35x над AR, 1.21x над EAGLE-3 | Мотивация и механизм |
| [arXiv:2608.02989 AcceptMoE](https://arxiv.org/abs/2608.02989) | paper, 2026-08-04 | Verifier-side expert selector: token count, activated-expert union size и expert-weight traffic — разные метрики стоимости; self-sizing expert set на блок верификации; 1.29x в памяти, 2.06x при offload | Union как отдельная метрика стоимости — опубликовано |
| [arXiv:2602.16052 MoE-Spec](https://arxiv.org/abs/2602.16052) | paper, 2026-02-17 | Фиксированный expert capacity на слой при верификации, дроп хвоста экспертов | Expert budgeting |
| [vllm-ascend#21594](https://github.com/vllm-project/vllm-ascend/pull/21594) | open (draft), 2026-11-11 | Anchor-union activation routing для DSpark/DFlash: suffix-строки ограничены объединением экспертов anchor-строк, чтобы уменьшить активированный набор | Union применяется к роутингу, а не к выбору строк — но клетка соседняя |
| [arXiv:2611.04055 HybridSpec](https://arxiv.org/abs/2611.04055) | paper, 2026-11-02 | После первого MoE-роутера решает по наблюдаемым назначениям экспертов, оставить ли лишний токен | Expert-aware усечение верификации |

**Вердикт: ALREADY DONE.** В заявленной формулировке идея опубликована дважды: EcoSpec — как критерий выбора драфтов, EVICT и AcceptMoE — как стоимость union при усечении. Не покрыто только кросс-запросное объединение в одном launch — это расширение (см. D2), а не новая идея. Заявлять expert-union-aware draft selection как свою новизну нельзя.

## 4. Идея 4 — per-step host-протокол блочного драфтера вне CUDA-графа на последней стадии PP

**Что мы утверждаем.** У нас DFlash2-драфтер на последней стадии PP исполняет свой шаговый хост-протокол вне захваченного графа (FLASH_DFLASH_PP=2), и это сознательный выбор — в отличие от (а) доставки tap hidden states между стадиями и (б) режима всё в графе.

| Prior art | Тип / дата | Что делает | Пересечение |
|---|---|---|---|
| [SGLang docs (DFlash/DFlash2 + DP attention)](https://docs.sglang.io/docs/advanced_features/speculative_decoding) | docs, 2026-12 | Draft execution stays eager; eligible target verify batches can use CUDA graphs | Ровно eager-драфтер рядом с graphed verify, и это задокументировано |
| [sgl-project/sglang#51697](https://github.com/sgl-project/sglang/pull/51697) | open (draft), 2026-11-20, 23 файла | Keep the draft eager by default; флаг --speculative-draft-cohort-cuda-graph захватывает только тело драфтера; Keep CPU PLAN/COMMIT and selector work outside draft capture | Наш host-протокол вне графа — их явная формулировка |
| [vLLM#50514](https://github.com/vllm-project/vllm/pull/50514) | **merged**, 2026-09-05 | EAGLE3/dflash/dspark под PP: драфтер только на последней стадии; aux hidden states едут через IntermediateTensors; PP forwarding, sampled-token и draft-token broadcast выполняются в PPHandler вне captured forward; полные CUDA-графы сохранены | Драфтер на последней стадии PP + relay вне графа — уже merged; отличие только в том, что они возят tap |
| [sgl-project/sglang#46320](https://github.com/sgl-project/sglang/pull/46320) | open, 2026-10-24 | Support EAGLE3 under pipeline parallelism by relaying auxiliary hidden states | Тот же паттерн в SGLang |
| [sgl-project/sglang#41801](https://github.com/sgl-project/sglang/pull/41801) | open, 2026-09-30 | pp_spec_wire.py: adaptive proposals в PP-буферах фиксированной ёмкости; relay вне графа | PP-специфика relay |
| [arXiv:2609.37532 DScale](https://arxiv.org/abs/2609.37532) | paper, 2026-09-29 | Fixed-address workspaces и переиспользование графов при меняющихся границах верификации | Меняющаяся ширина без перезахвата графа — решено иначе |
| [sgl-project/sglang#55442](https://github.com/sgl-project/sglang/pull/55442) | open, 2026-12-04 | Прямоугольный [bs, K_batch] и CUDA-graph compatible: verify в графе, драфтер отдельно | Компромисс в нашу сторону |

**Вердикт: PARTIAL.** Eager-драфтер рядом с graphed target с объяснением почему уже есть в SGLang (docs и PR #51697). Драфтер на последней стадии PP уже merged в vLLM (#50514). Не занято только пересечение в нашей форме: последняя стадия PP, где tap-состояний физически нет (у нас их не возят), поэтому протокол шага целиком на хосте, и это описано как режим с ценой и выигрышем, а не как WIP. Это инженерное утверждение, а не research-вклад; его место — issue/PR, не статья.

## 5. Идея 5 — словарные и корпусные lookup-драфты в широком шаге под PP

**Что мы утверждаем.** Внешний пользовательский словарь (не n-gram промпта) даёт драфты, которые верифицируются широким шагом (64 строки) под PP, вместе с MTP-драфтами.

| Prior art | Тип / дата | Что делает | Пересечение |
|---|---|---|---|
| [SGLang NGRAM: внешний корпус, #22203](https://github.com/sgl-project/sglang/pull/22203) | merged, 2026-04-07 | Несколько suffix automaton'ов и HTTP API добавления корпуса; флаги --speculative-ngram-external-corpus-path, -external-sam-budget, -external-corpus-max-tokens ([#42687](https://github.com/sgl-project/sglang/pull/42687), open, 2026-10-06) | Внешний корпус как драфтер — есть |
| [SGLang ngram_worker.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/ngram_worker.py) | код, 2026-12 | draft_forward_extend(..., pp_proxy_tensors=...) — NGRAM проходит через PP-plumbing; [#55759](https://github.com/sgl-project/sglang/pull/55759) (open, 2026-12-06) правит pp_proxy_tensors для MTP и UNO-воркеров | Lookup под PP — есть в коде |
| [vLLM docs: Suffix Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/) | docs, 2026-12 | GPU-корпус ответов (1M токенов), enable_adaptive_verification для suffix, оценка acceptance по источнику, длине матча и позиции | Корпус плюс адаптивная верификация — есть |
| [vLLM#60615](https://github.com/vllm-project/vllm/pull/60615) | open, 2026-10-08, +521/-99 | speculative_config.ngram_lookup для method=mtp: lookup-драфты вместо MTP-шагов; +28 % на copy-heavy, +15-17 % Blazedit; Batches of more than one request are unchanged | Словарь плюс MTP — есть, но один запрос и без PP |
| [vLLM#57817](https://github.com/vllm-project/vllm/pull/57817) | open, 2026-09-20 | Reject ngram_gpu with pipeline parallelism | В vLLM lookup плюс PP запрещён (контраст с SGLang) |
| [llama.cpp tools/server/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#L164) | docs, 2026-12 | -lcs, --lookup-cache-static FNAME — статический словарь; --spec-type ngram-mod с --spec-ngram-mod-n-match 24; draft-dflash2 в списке типов | Пользовательский словарь — есть |
| [llama.cpp#34007](https://github.com/ggml-org/llama.cpp/issues/34007) | open, 2026-12-07 | Запрос: статическое lookup-дерево с confidence-gating как драфтер | Наша связка уверенность x матч — их запрос |
| [arXiv:2610.01108 AgSpec](https://arxiv.org/abs/2610.01108) | paper, 2026-10-01 | Retrieval-SD для кодинг-агентов: сессионный, воркспейсный и глобальный корпус, ограничение draft length по агенту и дрейфу ходов | Словарь плюс политика длины — есть |
| [sgl-project/sglang#52233](https://github.com/sgl-project/sglang/pull/52233) | open, 2026-11-22 | Prompt-lookup внутри DFlash: блок заменяется lookup-токенами там, где есть длинный матч | Словарь плюс блочный драфтер |

**Вердикт: PARTIAL.** Корпусные lookup-драфты, в том числе под PP, есть (SGLang NGRAM). Словарь плюс MTP есть (vLLM #60615), но single-request и без PP. Не занято: словарь и MTP одновременно в одном широком верифицируемом шаге на батче больше 1 под PP. Это узкая, но проверяемая претензия; формулировать её надо как same-step composition, а не как lookup decoding.

## 6. Идея 6 — детерминированный judge-free harness: solved tasks/hour и time-to-correct

**Что мы утверждаем.** Бенчмарк multi-agent coding-нагрузки, который меряет goodput в решённых задачах в час и время до корректного решения, без judge-модели, и годится для A/B спек-декодинга.

| Prior art | Тип / дата | Что делает | Пересечение |
|---|---|---|---|
| [mila-iqia/milabench benchserve/swebench.py](https://github.com/mila-iqia/milabench/blob/main/benchmate/benchmate/benchserve/swebench.py) | код, 2026-11 (репозиторий активен) | SWE-bench Verified (quick 50 / full 281) через официальный harness, mini-swe-agent, workers: 4, счёт solved / n (Wilson), agent_hours, solved_per_hour, agent time per solved task, разбор причин (step_limit, looped), instances.jsonl для парных сравнений | Детерминированная проверка плюс solved/hour плюс время до решения — уже есть, judge-free |
| [Hibana arXiv:2611.10469](https://arxiv.org/abs/2611.10469) | paper, 2026-11-07 | Метрика agentic tasks per hour: +3.4x задач в час над vLLM, SGLang, llama.cpp на DGX Spark | Задачи в час как главная метрика движка — уже есть |
| [vLLM vllm/benchmarks/serve.py](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) | код, 2026-12 | request_goodput = good_completed / dur_s только по SLO (ttft, tpot, e2el); issue [#60414](https://github.com/vllm-project/vllm/issues/60414) (open, 2026-10-07) просит SLO-attainment и output-token goodput | Goodput движка — про латентность, не про корректность |
| [genai-perf docs/goodput.md](https://github.com/triton-inference-server/perf_analyzer/blob/main/genai-perf/docs/goodput.md) | код и docs, 2026-12 | goodput_calculator — SLO-based goodput | То же |
| [llm-d/llm-d-benchmark](https://github.com/llm-d/llm-d-benchmark) | репозиторий, pushed 2026-12-11 | Kubernetes-harness, treatment'ы, отчёты Prometheus, eval-контейнеры на задачу | Инфраструктура для A/B есть, метрика — не задачи в час |
| [SWE-bench harness](https://github.com/SWE-bench/SWE-bench) | код | Детерминированные тесты на инстанс | Основа для judge-free проверки |
| [arXiv:2608.24004 AgentSpec](https://arxiv.org/abs/2608.24004) | paper, 2026-08-25 | Анализ SD для батч-инференса агентов; under-utilization of dynamic token budgets | Метрики — скорость, не задачи в час |
| [arXiv:2612.14598 VistaSpec](https://arxiv.org/abs/2612.14598) | paper, 2026-12-09 | Деградация SD в долгих мультимодальных агентах; exact greedy outputs | Точность агентских траекторий при SD, но не tasks/hour |

**Вердикт: PARTIAL.** Сам harness (детерминированные проверки, judge-free, solved/hour, время до решения) уже существует — milabench; метрика задач в час уже используется как основная (Hibana). Не занято ровно одно: никто не использует такой harness как A/B спек-декодинга — все сравнения SD идут либо по tok/s, либо по SLO-goodput. Это дешёвая и чистая позиция, но это применение, а не новая метрика.

---

## 7. Где мы можем быть первыми

### D1. Бюджет строк на стадию PP (главное направление)

**Почему свободно.** vLLM документирует, что adaptive verification несовместим с PP (cost curves только на последней стадии); SGLang в открытом #41801 релеит одну конфигурацию на все стадии; все опубликованные аллокации (vLLM AV, DFly, LoopSeer, ForeSpark, D-cut, FACT) делят бюджет между запросами одной стадии. Словосочетания per-stage row budget и water-filling в коде обоих движков не встречаются (search/code: 0 совпадений). У нас бюджет строк и так живёт в lkb::seg_rows и lkb::cap(MAXM, nrun, kb), и cap делит его поровну между сегментами вызова — то есть у нас есть ровно та точка, которой нет у других.

**Минимальный эксперимент (1 патч, 1 таблица).** Заменить равное деление в lkb::cap на два режима: (a) EV-пропорционально (E[match_len] x p_accept по EMA на слот), (b) water-filling по предельной цене строки на стадии (данные уже собираются в [w64-cost]: Slot::cuse_rows и cutil[4]). Прогнать bench/w64 при PP 23/17, W16/W32/W64, 4 слота: tok/s, accepted tokens/step, rows/step, p50/p99. Ожидаемая таблица: equal share / EV-proportional / water-filling с разницей в accepted tokens/step при том же числе прочитанных экспертов.

**Где видно.** Комментарий с патчем и таблицей в [sgl-project/sglang#41801](https://github.com/sgl-project/sglang/pull/41801) (открытый PR ровно про adaptive и PP) плюс отдельный issue в vLLM со ссылкой на docs AV (там прямо написано, что при PP это не поддерживается). Upstream-видимость без конкуренции с уже влитым кодом.

### D2. Union экспертов как валюта аллокации строк, а не как критерий выбора дерева

**Почему свободно.** EcoSpec, AcceptMoE и EVICT работают внутри запроса (дерево или блок верификации). vllm-ascend #21594 применяет union к роутингу (anchor-union), а не к тому, какие строки вообще верифицировать. Никто не считает предельный прирост union по всему батчу одного launch при жёстком лимите строк.

**Минимальный эксперимент.** На 4 слотах и W64 логировать delta union на строку (данные о прочитанных экспертах уже есть в pin_stats), построить кривую union(rows), затем заменить жадный EV на EV / delta union. Метрика: union (211-222 из 256 на W64) при том же accepted tokens/step; цель — меньший union при том же goodput.

**Где видно.** Тред [vllm-ascend#21594](https://github.com/vllm-project/vllm-ascend/pull/21594) (соседняя тема и те же ревьюеры) плюс таблица в docs/WIDE-BATCH-POLICY.md; при хорошем результате — workshop (MLSys или NeurIPS-W по inference).

### D3. Judge-free agent A/B для спек-декодинга

**Почему свободно.** Harness есть (milabench), метрика есть (Hibana), но ни один не сравнивает спек-декодинг-армсы на детерминированных задачах: движки меряют SLO-goodput, исследователи — tok/s.

**Минимальный эксперимент.** mini-swe-agent плюс SWE-bench Verified quick (50 задач), 2 армса (spec on/off) на одной GPU, метрики: solved/hour, медианное время до корректного решения, tok/s, и обязательно идентичность патчей между армсами (lossless-проверка). Около дня работы и одна таблица.

**Где видно.** PR в [llm-d/llm-d-benchmark](https://github.com/llm-d/llm-d-benchmark) (eval-контейнеры уже поддерживаются) или комментарий в [vLLM#60414](https://github.com/vllm-project/vllm/issues/60414) с предложением output-token и task goodput; таблица в docs/RESULTS.md.

**Если выбирать одно — D1.** Это единственная ось, где у нас есть уникальная механика (строки на сегмент в персистентном PP-конвейере), а у соседей — документированный запрет или обход. D3 — самый дешёвый способ получить публичную таблицу, D2 — самый рискованный (конкурирует с двумя опубликованными линиями).

---

## 8. Не стоит заявлять

| Что выглядит новым у нас | Кто уже сделал | Дата | Формулировка, которую нельзя использовать |
|---|---|---|---|
| EMA-адаптивная ширина верификации | SGLang #21599 (merged) и docs target_steps = clamp(round(ema)+1) | 2026-04-20 | первыми сделали adaptive verify width по EMA accepted length |
| Глобальный бюджет верификации, распределяемый по запросам по EV | vLLM Adaptive Verification (docs), AngelSpec и DFly (2607.25852), LoopSeer (2612.10513), ForeSpark (2611.13442), D-cut (2607.14647), FACT (2611.23463) | 2026-07-16 ... 2026-12-07 | аллокация фиксированного бюджета строк по ожидаемой цене вместо равной доли |
| Expert-union-aware выбор драфтов | EcoSpec (2607.12696), EVICT (2605.00342), AcceptMoE (2608.02989), MoE-Spec (2602.16052) | 2026-02-17 ... 2026-08-04 | первыми выбираем драфты по объединению активируемых экспертов |
| Eager-драфтер рядом с graphed verify | SGLang docs (Draft execution stays eager), #51697 (keep CPU PLAN/COMMIT outside draft capture) | 2026-11-20 | первыми исполняем host-протокол драфтера вне CUDA-графа |
| Драфтер на последней стадии PP и relay вне графа | vLLM #50514 (merged), SGLang #46320, #41801 | 2026-09-05 | первыми поставили драфтер на последнюю стадию PP |
| Lookup и словарь как драфтер, в том числе под PP | SGLang NGRAM и внешний корпус #22203; llama.cpp -lcs; vLLM suffix | 2026-04-07 | первыми верифицируем словарные драфты под pipeline parallelism |
| Словарь плюс MTP в одном шаге | vLLM #60615 (ngram_lookup поверх MTP) | 2026-10-08 | первыми совместили lookup и MTP (их ограничение — один запрос, но сама идея занята) |
| Задачи в час и solved/hour как метрика | milabench swebench.py, Hibana (2611.10469) | 2026-11 | первыми меряем goodput в решённых задачах в час |
| PP-спек-декод на потребительских асимметричных линках | MiniMesh (2612.03838): PP=3 и K+1 верификация на Thunderbolt 4, dual-speed TB4 cliff | 2026-12-02 | первыми запускаем спекулятивное декодирование на PP через асимметричные потребительские линки |
| Water-filling как термин | prior art нет | — | нельзя заявлять как новизну: эффект уже достигается жадным EV-ранжированием в vLLM AV, water-filling — только формулировка |

---

## 9. Ограничения обзора и как воспроизвести

**Ограничения.** (1) search/code в GitHub ищет только default branch и не индексирует историю: PR, влитые до переезда файлов, могли не попасть в выдачу; для ключевых пунктов состояние проверялось через repos/*/pulls/{n} (merged_at). (2) Тела PR читались первые 1-3 КБ; обсуждения в комментариях полностью не вычитывались, поэтому фраза PR делает X — это заявление автора в описании, а не проверенный код. (3) arXiv API отдаёт только метаданные: выводы о механике — по абстрактам, полные тексты не читались. (4) Не нашли не равно не существует: для каждой идеи проверялось 4-8 формулировок на GitHub и 3-6 на arXiv. (5) Даты — по API в UTC, время просмотра — 2026-12-14.

**Ключевые запросы (для повторного прогона).**

```bash
gh api -X GET search/issues --raw-field q='repo:sgl-project/sglang adaptive speculative pipeline parallel'
gh api -X GET search/issues --raw-field q='repo:vllm-project/vllm adaptive speculative decoding'
gh api -X GET search/issues --raw-field q='repo:vllm-project/vllm ngram mtp combine hybrid'
gh api -X GET search/issues --raw-field q='repo:ggml-org/llama.cpp ngram lookup decoding'
gh api -X GET search/code  --raw-field q='repo:vllm-project/vllm water_fill OR waterfilling'
gh api -X GET search/code  --raw-field q='repo:sgl-project/sglang SGLANG_ENABLE_PP_SPEC'
curl 'http://export.arxiv.org/api/query?search_query=all:%22adaptive+verification%22+AND+all:%22speculative+decoding%22&max_results=10'
curl 'http://export.arxiv.org/api/query?search_query=all:%22verification+budget%22+AND+all:%22speculative%22&max_results=10'
```

**Файлы-источники в этом дереве:** docs/UPSTREAM-STATE.md (что уже в upstream QEngine), docs/UPSTREAM-LOOKUP-GAP.md (lookup под PP), docs/WIDE-BATCH-POLICY.md (точка lkb::cap, стоимость строк), docs/SM86-PROFILE.md (числа по W16/W32/W64).
