# DEAD-ENDS: архив «не повторять» — open-source инференс 2025–2026

Дата сборки: **2026-12-14**. Дерево `/home/aleksei/Projects/homelab/ai/qengine`, HEAD `4c4a983` (ветка `feat/w64-pp`).
Ничего не запускалось (docker/GPU запрещены), только чтение чужих доков, GitHub и статей.

## Зачем этот файл

Мы переоткрываем одни и те же идеи каждые две недели: «а давайте шире verify», «а давайте adaptive по энтропии»,
«а давайте split-K на GEMV», «а давайте DFlash2 на стадию 0». Половина этого уже пробовалась в 2025–2026 в vLLM,
SGLang, llama.cpp, TensorRT-LLM, Strata, ExLlamaV3, KTransformers и QEngine — и была откачена, закрыта или
задокументирована как failed invariant. Здесь собраны 20 разобранных случаев, у каждого — ссылка с датой, причина
провала (по возможности словами мейнтейнера) и следствие для нашего плана с привязкой к `docs/ROI-ROADMAP.md`.

Легенда:

- **VERIFIED** — есть ссылка, дата и либо цитата из первоисточника, либо измерение из тела PR/треда.
- **INFERRED** — публичной формулировки причины нет; вывод по состоянию PR (закрыт без вливания, реверт через N дней) и по диффу.

Методика: GitHub search API (`is:pr`, `is:issue`, `Revert in:title`, `is:unmerged`), тела PR и треды комментариев;
архив failed-invariant экспериментов Strata [#8454](https://github.com/Niko1221/Strata/issues/8454); инженерный корпус
[lxe/inference-optimization](https://github.com/lxe/inference-optimization); блог fergusfinn.com. Окно: 2025-01 — 2026-12-14,
даты в UTC. Ссылки проверялись 2026-12-14; PR могли измениться после этой даты.

Оговорка про «блоги о том, что не сработало»: публичных таких текстов мало — индустрия пишет в основном успехи, а провалы
оседают в PR-тредах и архивах. Поэтому 18 из 20 записей ниже — GitHub (PR/issue/архив), одна — инженерный корпус
lxe/inference-optimization, одна — блог fergusfinn (не тупик, а предупреждение про cost curve). Это не пробел поиска:
по запросам «what didn't work», «we reverted», «no speedup» за 2025–2026 ничего сопоставимого по конкретике не нашлось.

## Что уже задокументировано и здесь не дублируется

| где | что | почему не повторяем |
|---|---|---|
| `docs/FRONTIER-SCAN.md`, §Свежие тупики п.1 | SGLang #50156 → реверт #50703: мегабандл opt-in оптимизаций для hybrid GDN + QSA + MoE, 66 файлов, откачен в день вливания | цитата `kpham-sgl` уже там; здесь не пересказываем |
| `docs/FRONTIER-SCAN.md`, §Свежие тупики п.2 | llama.cpp #34389: graph capture на принимающей GPU не нужен при `CUDA_SCALE_LAUNCH_QUEUES=4x` | закрыт автором 2026-12-13; вывод про очереди запуска уже записан |
| `docs/FRONTIER-SCAN.md`, §Свежие тупики п.3 | Strata #9396: adaptive verify по энтропии логитов, AUROC 0.42–0.54 на циклах починки багов | закрыт 2026-12-11; используется здесь как ссылка в A-разделе, без пересказа |
| `docs/FRONTIER-SCAN.md`, §Свежие тупики п.4 | exllamav3 #630 и QEngine #124: `closed` ≠ «отвергнуто» | это не тупики, а политика репозиториев; здесь — в «Что не является тупиком» |
| `docs/ROW64-CEILING.md`, §R0 (строка 73) | гипотеза «предел 48 строк / 6 тайлов» — отрицательный результат поиска по коду | чтобы никто не искал снова |
| `docs/ROW64-CEILING.md`, §R1 (строка 85) | `QE_DEC_GEMM=33` / `mm4()` / `gemm_w4` как причина порчи на 49 строках — отвергнут замером 01:20 | чтобы не проверять снова |

## Сводка

| # | Область | Что провалили | Ссылка | Дата | Вердикт | R# |
|---|---|---|---|---|---|---|
| W1 | wide verify | >4 черновиков: тихая порча сжатого состояния | [sglang#34189](https://github.com/sgl-project/sglang/pull/34189) | 2026-08-09 | VERIFIED | R2, R10 |
| W2 | wide verify | verify-scratch = черновики × целый mamba-пул (~24 ГБ/ранг) | [sglang#34191](https://github.com/sgl-project/sglang/pull/34191) | 2026-08-09 | VERIFIED | R2, R8 |
| W3 | wide verify | suffix-драфты внутрь дерева: +0.45 % fresh, −8 % прозы | [strata#8452](https://github.com/Niko1221/Strata/pull/8452) | 2026-12-06 | VERIFIED | R3, R8 |
| W4 | wide verify | `FLASH_MTP_K` выше профиля — тихий no-op | [qengine#120](https://github.com/bpx03/QEngine/pull/120) | 2026-12-09 | VERIFIED | R2, R5 |
| W5 | wide verify | прунинг головы DFlash2: −10.7 % декода при −6 % латентности драфта | [strata#8449](https://github.com/Niko1221/Strata/pull/8449) | 2026-12-06 | VERIFIED | R8 |
| A1 | adaptive | жёсткий `min_t`, linear-chain Renewal-Reward, UBTree T=12..16, all-VRAM cost prior | [strata#8454](https://github.com/Niko1221/Strata/issues/8454) | 2026-12-06 | VERIFIED | R5 |
| A2 | adaptive | калибровка на dummy-токенах врёт на MoE; монотонность и сетка графов | [vllm#73474](https://github.com/vllm-project/vllm/pull/73474) | 2026-12-10 | VERIFIED | R5 |
| A3 | adaptive | cost table DFlash2 без строки PP2/4 карт; подмена строки — регрессия | [qengine#135](https://github.com/bpx03/QEngine/issues/135), [#88](https://github.com/bpx03/QEngine/issues/88) | 2026-12-13 / 12-08 | VERIFIED | R5, R8 |
| G1 | GDN state | смена default eviction (GDS) для Mamba/GDN по одному трейсу | [sglang#50118](https://github.com/sgl-project/sglang/pull/50118) | 2026-11-12 | VERIFIED | R7 |
| G2 | GDN state | 1/2-проходный FP16 GDN scan: −23…29 % времени, KL до 2.28 | [strata#8441](https://github.com/Niko1221/Strata/pull/8441), [#8442](https://github.com/Niko1221/Strata/pull/8442) | 2026-12-06 | VERIFIED | R8, R2 |
| G3 | graph+GDN | symm-mem под CUDA graph + spec: accept 1.000 или мусор без ошибки | [sglang#33037](https://github.com/sgl-project/sglang/pull/33037) | 2026-07-31 | VERIFIED | R8, R2 |
| K1 | split-K | atomicAdd split-K на 3090 при M=8: 0 ускорения и сломанный детерминизм | [lxe corpus](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/decode-gemv-split-k-sizing.md) | 2026-12-09 | VERIFIED | вне ростера, R10 |
| K2 | split-K | AVX2 split-K: 8–16 work units, barrier tail, регрессии на AMD | [exllamav3#683](https://github.com/turboderp-org/exllamav3/pull/683) | 2026-12-06 | VERIFIED | вне ростера |
| K3 | split-K | router GEMV (Triton ≤16 токенов + CuTe DSL gate GEMM) откачен через 2 дня | [trtllm#17590](https://github.com/NVIDIA/TensorRT-LLM/pull/17590) | 2026-08-13 | INFERRED | вне ростера |
| C1 | graph+spec | MTP/Eagle3 worker: краш захвата generation-графов, exit 134 | [trtllm#15217](https://github.com/NVIDIA/TensorRT-LLM/pull/15217) | 2026-06-10 | VERIFIED | R8, R2 |
| E1 | offload prefetch | prefetch перезаписал `alpha-0` GDN текущего сплита | [llama.cpp#33496](https://github.com/ggml-org/llama.cpp/pull/33496) | 2026-12-01 | VERIFIED | вне ростера, R7 |
| E2 | offload | expert-reduce ядро: «weird perplexity», откат | [llama.cpp#17100](https://github.com/ggml-org/llama.cpp/pull/17100) | 2025-11-08 | VERIFIED | R2, вне ростера |
| P1 | PP+spec | DSpark на PP: влит 09-23, откачен 09-24; висящий FIFO и дедлок warmup | [vllm#56956](https://github.com/vllm-project/vllm/pull/56956) → [#58484](https://github.com/vllm-project/vllm/pull/58484) | 2026-09-23/24 | VERIFIED | R8, R9 |
| P2 | PP+spec | MTP/ngram + PP>1: три разных падения, PP0-воркеры умирают | [vllm#49355](https://github.com/vllm-project/vllm/issues/49355) | 2026-07-21 | VERIFIED | R8, R9 |
| P3 | PP+spec | draft-only чекпойнт под PP: сервер стартует, черновики почти все отвергнуты | [vllm#71719](https://github.com/vllm-project/vllm/pull/71719) | 2026-12-12 | VERIFIED | R8, R9 |

Привязка R# — по `docs/ROI-ROADMAP.md` на 2026-12-14: R1 — строка 40, R2 — 41, R3 — 42, R4 — 43, R5 — 44, R6 — 45,
R7 — 46, R8 — 47, R9 — 48, R10 — строка 35 (§0, «W31 по умолчанию»). Если роадмап перепишут, номера R останутся,
строки — сверить.

---

## 1. Широкая верификация и много черновиков

### W1. «Больше 4 черновиков»: тихая порча состояния, а не ускорение

**Что пробовали.** Поднять `--speculative-num-draft-tokens` выше 4 на гибридной модели (DeepSeek-V4, слои со сжатием
KV + линейное внимание). План записи сжимаемого KV считался от оптимистичного `seq_len = prefix_len + num_draft_tokens`,
а откат — от `prefix_len + accept_len`; запас в `c_plan.cuh` был захардкожен:

```cpp
constexpr int32_t kMaxMTPDraftTokens = 4;
const auto mtp_pad = std::min(ring_size - compress_ratio, kMaxMTPDraftTokens);
```

**Ссылка/дата.** [sgl-project/sglang#34189](https://github.com/sgl-project/sglang/pull/34189), 2026-08-09 (merged).
Это фикс, но он же фиксирует провал: до него шире 4 «работало» тихо неправильно.

**Почему провалилось (слова автора).** «With `--speculative-num-draft-tokens > 4` the plan under-writes the ring, and a
later compression reads stale slots. This fails silently — no illegal access, no NaN, no assertion, just wrong compressed
state.»

**Что это значит для нас.** У нас `MAXM` = 44 строки запуска при `kMaxSlots` = 32, и позиция строки в запуске ≠ слот
штатно на каждом шаге. Любой планировщик, который пишет состояние по числу черновиков, а откатывает по числу принятых,
обязан писать **все** committed токены — иначе ровно эта тихая порча. Проверять надо не «ширину», а инвариант записи
состояния на каждом W (16 / 31 / 44): все сегменты (conv_pend/rec_pend, история слота lookup, ring сжатия), все
committed позиции, и negative-тест «W+1 даёт тот же текст, что W» на копирующих фикстурах.

**Роадмап.** R2 (строка 41) — задерживает: без аудита записи состояния «починить 33-ю строку» нельзя считать закрытым
для >32. R10 (строка 35) — убивает надежду «потенциально 61 строка, если баг общий»: тихая порча на 49–63 не проявится
как падение паритета, она проявится как редкий другой текст.

### W2. Цена широкого verify: scratch = черновики × целый пул состояний

**Что пробовали.** Держать полный verify-механизм (снапшоты per-draft-token состояний + захваченные target-verify
графы) на всех рангах, включая prefill-сервер PD-развёртывания, для гибридных GDN/KDA-моделей.

**Ссылка/дата.** [sgl-project/sglang#34191](https://github.com/sgl-project/sglang/pull/34191), 2026-08-09 (merged 2026-08-10).

**Почему провалилось (измерение из PR).** `intermediate_ssm_state_cache ≈ num_draft_tokens × (whole mamba pool)` плюс
`intermediate_conv_window_cache`. При пуле 256 слотов (~6 ГБ `ssm_state` на ранг) и `num_draft_tokens=4` это
«**~24 GB of dead weight per rank**»; плюс захваченные, но никогда не проигрываемые графы и warmup в TARGET_VERIFY.

**Что это значит для нас.** Стоимость широкого verify на GDN растёт как W × пул, а не как W. Наши 24 ГБ и так делят
веса (23/17) и KV; при W=44 снапшоты строк — вторая статья после smem `k_moe_dn_g` (см. `docs/CHECKPOINT.md`).
Прежде чем поднимать W, надо либо снять пер-строчные снапшоты (deferred replay, ReplaySSM — у нас уже есть
`conv_pend`/`rec_pend`), либо считать бюджет: W × state_pool ≤ X ГБ. Иначе +36 % от R2 съест VRAM.

**Роадмап.** R2 (строка 41) — задерживает (память, а не только корректность). R8 (строка 47) — прямо ограничивает
batched DFlash2: при C>1 умножается и число одновременных verify-окон.

### W3. Склейка suffix-драфтов с деревом: +0.45 % на fresh, −8 % на прозе

**Что пробовали.** Слить `ShadowSam` / `SuffixDrafter` (правки-суффиксы) прямо в `T<=8` `UBTree` рядом с ветками
DFlash2, чтобы одна verify-окно проверяла и дерево, и суффикс-правки (`STRATA_UBTREE_SFX`).

**Ссылка/дата.** [Niko1221/Strata#8452](https://github.com/Niko1221/Strata/pull/8452), 2026-12-06 (закрыт в день открытия).

**Почему провалилось (измерение + инвариант).** `fresh_df2` 758.09 → 761.47 tok/s (+0.45 %), `edit_w64` −0.09 %,
а `hard_prose` 514.72 → 510.45 tok/s (−0.83 %, 0/2 побед); в ранних свипах Mode A проза падала до **−7.98 %**, когда
суффикс-ветки вытесняли более вероятные слоты DFlash2. Инвариант «zero-regression prose» не выполнен; автор оставил
рецепт: строгий posterior-confidence гейт.

**Что это значит для нас.** У нас три источника черновиков (lookup, MTP, DFlash2) и общий бюджет строк. Склейка их
в один блок без гейта по качеству даёт ровно этот эффект: средний accept растёт, проза падает. R3 (`[lkdrop]`) должна
логировать accept **по источнику** и по типу фикстуры, а не только суммарный; смешивать источники можно только с
порогом на прозе.

**Роадмап.** R3 (строка 42) — задерживает (телеметрия должна стать per-source). R8 (строка 47) — задерживает:
batched DFlash2 + lookup в одном окне — это ровно тот класс смешивания.

### W4. `FLASH_MTP_K` выше профиля — тихий no-op, а не «больше черновиков»

**Что пробовали.** Поднять число MTP-черновиков через `FLASH_MTP_K` (4 и 5 вместо 3) на Flash-Next, ожидая более
широкий verify.

**Ссылка/дата.** [bpx03/QEngine#120](https://github.com/bpx03/QEngine/pull/120), 2026-12-09 (open; измерение автора).

**Почему провалилось (цитата).** «On 2.1.0, Flash-Next, TP4: `FLASH_MTP_K=4` and `FLASH_MTP_K=5` produced
**byte-identical** cells to `=3` — same text shas, same steps, same `tokens/step` — while `--mtp-k 4` and `--mtp-k 5`
changed both.» Причина: сервер просит `mtp_k` профиля (3), C API режет запрос через `e->kmax = env_int(...)`, то есть
`FLASH_MTP_K` — **потолок запроса**, а не число черновиков.

**Что это значит для нас.** Наша ширина задаётся `MAXM`/`MAXP`, и `MAXP-1` входит в закон; наша правка 32→44 меняет
именно этот член. Если мы добавим свой env «шире», он может молча срезаться — и A/B «k=4» покажет ноль. Закон должен
жить в одной `constexpr`-функции и печататься в лог, когда потолок реально сработал (`mtp_k_eff(requested, cap)`).

**Роадмап.** R2 (строка 41) — задерживает: без лога «потолок срезал» половина замеров ширины может быть no-op.
R5 (строка 44) — задерживает: политика ширины должна видеть фактическое k, а не запрошенное.

### W5. Прунинг головы драфтера: −10 µs латентности драфта, −10.7 % декода

**Что пробовали.** Оставить в голове DFlash2 только частотный шортлист 32K+512 строк из 248K (чтобы голова
поместилась в L2 RTX 5090) — `STRATA_DF2_L2_HEAD`.

**Ссылка/дата.** [Niko1221/Strata#8449](https://github.com/Niko1221/Strata/pull/8449), 2026-12-06 (закрыт).

**Почему провалилось (измерение + слова автора).** `df2_ms` 0.482 → 0.451 мс (16K), но `fresh_df2`: accept-length
4.06 → 3.64 (−10.3 %), декод 741.5 → 662.5 tok/s (**−10.7 %**) при том же SHA выхода. «A static frequency shortlist +
prompt-token union drops rare code/identifier/punctuation tokens that the target model actually emits on fresh
generation, costing ~0.42 accepted tokens per round — far outweighing the 10–31 µs saved in draft head matmul.»
Родственный [#8450](https://github.com/Niko1221/Strata/pull/8450) (NVFP4-голова): AL 4.06 → 3.92, −4.73 % tok/s.

**Что это значит для нас.** INT6-голова DFlash2 — очевидный кандидат «сжать/ускорить», но выигрыш латентности
драфтера меньше, чем потеря одного принятого токена за раунд. Гейт — только accept-length и tok/s на fresh/копирующих
фикстурах, не латентность драфта. Наши 3090 тем более: L2 6 МБ, шортлист придётся резать агрессивнее → потеря AL
будет больше.

**Роадмап.** R8 (строка 47) — задерживает: любая «оптимизация» головы DFlash2 перед batched-режимом должна
проходить AL-гейт; иначе batched ускорит уже испорченный accept.
---

## 2. Adaptive speculation

### A1. Политики ширины, которые уже отвалились (архив Strata)

**Что пробовали.** Несколько способов выбирать длину спекуляции на ходу: жёсткий пол `min_t=4`; планировщик ширины
«linear-chain Renewal-Reward» (схема выбора по накопленной награде, а не по измеренной кривой приёма); `UBTree` `T=12..16`
при `block_size=8`; гистерезисный «спасатель прозы» DFlash2+MTP; LoRA-файнтюн DFlash2 на 18 последовательностях;
полностью VRAM-ный `DraftPolicy::kShapeVram[]` cost prior.

**Ссылка/дата.** [Niko1221/Strata#8454](https://github.com/Niko1221/Strata/issues/8454), создан 2026-12-06, обновлён
2026-12-08; раздел «Other Verified Dead Ends (RTX 5090 `sm_120`)».

**Почему провалилось (слова архива).** Все перечисленные пункты — в списке «Other Verified Dead Ends»: «Hard `min_t=4`
speculative floor, linear-chain Renewal-Reward width scheduling, `UBTree` `T=12..16` on `block_size=8`, hysteretic
DFlash2+MTP prose rescue, 18-seq LoRA DFlash2 fine-tune, and all-VRAM `DraftPolicy::kShapeVram[]` cost prior.»
Там же гардрейл: «never gate Track B on a single-prompt zero-flip check on `P_32K` (two unmodified baselines disagreed on
a near-tie argmax `760 <-> 27775`)».

**Что это значит для нас.** Наш R5 — «ширина по EMA принятой длины + дележ 64 строк». EMA — это не linear-chain
Renewal-Reward (нет накопления награды и нет цепи состояний), и это единственная причина, по которой R5 ещё жив.
Но из архива следуют три запрета: (1) никаких жёстких полов `min_t`; (2) никакого решения по одному прогону/одной
фикстуре; (3) cost prior, посчитанный «во VRAM», не заменяет измеренную кривую. Политика должна выбирать ширину по
измеренной на нашем стенде зависимости «принято/строка», а не по формуле награды.

**Роадмап.** R5 (строка 44) — задерживает: реализация уже идёт, но гейт «бьёт фикс 16 на обоих фикстурах» надо
дополнить запретом на полы и на решение по одной фикстуре. R10 (строка 35) — задерживает: W31 по умолчанию можно
включать только после того, как политика перестанет быть нужна на c=1.

### A2. Калибровка adaptive verify на dummy-токенах врёт на MoE

**Что пробовали.** Adaptive verification в vLLM: на старте профайлер гоняет `_dummy_run()`, строит кривую
«латентность шага от batch size», решатель выбирает, сколько черновиков верифицировать.

**Ссылка/дата.** [vllm-project/vllm#73474](https://github.com/vllm-project/vllm/pull/73474), 2026-12-10 (open).

**Почему провалилось (цитата).** «Startup profiling calls `_dummy_run()` with all-zero tokens and `is_padding=True`.
Every token routes to the same MoE expert, making large batches look much cheaper than real decode and causing the solver
to overshoot the 42-token monokernel cutoff at concurrency 16.» Второй баг: «Enforcing strict monotonicity across the
entire latency table flattens real cases where a larger tile-aligned graph is faster»; третий — в сетке захвата графа
не было кратных 6 (6, 18, 36, 42), то есть реальных ширин.

**Что это значит для нас.** У нас NE=256, TOPK=8, и `m*TOPK > NE` при 33+ строках — маршрутизация идёт в два прохода.
Нулевые dummy-токены у нас дадут ту же ложь: все строки в один эксперт, широкий батч покажется дешёвым, решатель
перелетит порог. Если мы вообще строим cost curve (R5), профилировать надо на реальном распределении маршрутизации
(наши фикстуры edit/repeat/copy), не требовать монотонности и брать сетку по фактическим ширинам (16/31/44), а не по
максимальной.

**Роадмап.** R5 (строка 44) — задерживает: без честной калибровки EMA-политика будет выбирать ширину по кривой,
посчитанной на неверном распределении. R2 (строка 41) — задерживает: порог, на котором ширина ломается, может быть
артефактом калибровки, а не приёма.

### A3. Cost table драфтера: нет строки для PP2 и для >2 карт

**Что пробовали.** Выбирать длину DFlash2-драфта по таблице стоимости, которая выбирает строку **только по числу карт**:
`a.cost[k] = (p_.ngpu > 1 ? c2 : c1)[k]`, где `c1` — одна карта, `c2` — **TP2**. Для четырёх карт строки нет; на PP2
таблица не калибрована вообще.

**Ссылка/дата.** [bpx03/QEngine#135](https://github.com/bpx03/QEngine/issues/135), 2026-12-13 (open), измерено на
4×RTX 5080; [bpx03/QEngine#88](https://github.com/bpx03/QEngine/issues/88), 2026-12-08 (closed) — процедура калибровки.

**Почему провалилось (цитаты).** В #135: «the comment above them says c1 is one card and `c2` is **TP2 short code**.
So TP3 and TP4 both read the TP2 row», а раздел 3 называется «Feeding the measured table back is a regression» — то
есть подставить свою измеренную строку вместо чужой не получается без регрессии. В #88 автор QEngine: «Flash-Next
has no cost table to calibrate. Its draft count is set by the draft head's confidence (`FLASH_MTP_CONF_KMIN` 3,
`FLASH_MTP_TAU` 0.60, `FLASH_MTP_CONF_KMAX` 5), defaults I picked from c=1 sweeps on 3090s.»

**Что это значит для нас.** Наш стенд — ровно тот случай, которого в таблице нет: 2×3090, `FLASH_PAR=pp`, split 23/17.
Строка `c2` (TP2) не описывает PP2: на PP2 другой оверхед шага и другая цена строки. Если R5 будет опираться на
таблицу, она будет врать в обе стороны. Правильно: замерить `10.71 + 0.424*rows мс` (наш профиль шага) для PP2 на
16/31/44 строках и подставлять **свои** коэффициенты; таблицу QEngine не трогать.

**Роадмап.** R5 (строка 44) — задерживает: cost-модель для PP2 надо мерить самим. R8 (строка 47) — задерживает:
та же таблица используется DFlash2-путём, который в PP2 сейчас медленнее MTP.

---

## 3. Батчевое GDN-состояние

### G1. Смена default-политики вытеснения состояний по одному трейсу

**Что пробовали.** Поменять политику вытеснения checkpoint'ов рекуррентного состояния на гибридных моделях
(Mamba / GDN / KDA) с `lru` на `gds` (GreedyDual-Size) по умолчанию — `--radix-eviction-policy gds`.

**Ссылка/дата.** [sgl-project/sglang#50118](https://github.com/sgl-project/sglang/pull/50118), 2026-11-12 (merged
2026-11-12) — реверт [#49430](https://github.com/sgl-project/sglang/pull/49430).

**Почему провалилось (цитата).** «#49430 changed the default eviction policy of recurrent-state checkpoints on hybrid
(Mamba / GDN / KDA) models from `lru` to `gds`. That is a default change for every such model, it was merged by mistake
before the default had been agreed on, and its evidence comes from one model and one trace.»

**Что это значит для нас.** R7 (chunked prefill + decode priority + park/resume) неизбежно трогает вытеснение
состояний: park/resume — это и есть «какие состояния держать, какие выгружать». Правило из этого тупика: менять
default нельзя по одному трейсу и одному типу модели; всё новое — opt-in, с числом слотов и p95 TTCS на нашем
агентском харнессе (R4). Иначе получим ровно «merged by mistake».

**Роадмап.** R7 (строка 46) — задерживает: политика park/resume должна быть opt-in и измерена на R4, а не включена
по умолчанию. R4 (строка 43) — без него это не проверить.

### G2. GDN-рекуррентность в FP16 Tensor Core: быстро, но KL до 2.28

**Что пробовали.** Ускорить GDN-префилл: убрать 3-проходный Ozaki-сплит (`hi*hi + hi*lo + lo*hi`) в `gdn_tc.cuh`
до одного FP16 MMA-прохода (NP=1) и до двух проходов (NP=2), с double-buffering и FP16 `hbuf`; цель — −25…30 % времени
рекуррентности.

**Ссылка/дата.** [Niko1221/Strata#8441](https://github.com/Niko1221/Strata/pull/8441) и
[#8442](https://github.com/Niko1221/Strata/pull/8442), 2026-12-06 (оба закрыты в день открытия).

**Почему провалилось (измерения + инвариант).** #8441: `gdn_rec` 183 → 140 мс (−23.5 %, FP32 hbuf) и 183 → 130 мс
(−29.0 %, FP16 hbuf), но 32K `kl = 2.284773` + top1 flip (27775 → 760) при пороге `max_kl <= 0.05`; 16K 0.463, 64K 0.600.
#8442: 16K `kl = 0.740629` + top1 flip, 64K 1.472904. Рецепт автора: «Keep full 3-pass Ozaki on the state-carrying
products (`S0*K`, `Dd*K`) while testing 2-pass only on the non-recurrent output terms (`S0*Q`, `D*P`).»

**Что это значит для нас.** Наш GDN-батч (44/64 строки, DFlash2-состояние, PP) — это state-carrying произведения на
каждом шаге. Если мы будем экономить MMA-проходы на `S0*K`/`Dd*K` ради скорости, поймаем тот же KL на 16–32K,
причём только на длинном контексте — наши короткие фикстуры этого не покажут. Гейт: 16K/32K/64K KL + top1 flip,
не только 4K-паритет.

**Роадмап.** R8 (строка 47) — задерживает: batched DFlash2 умножает число state-carrying проходов; экономия на
точности рекуррентности недопустима. R2 (строка 41) — задерживает: широкий verify увеличивает и число этих проходов.

### G3. CUDA graph + speculative decoding: accept 1.000 или мусор без ошибки

**Что пробовали.** Включить `--enable-symm-mem` (symmetric memory) под CUDA graphs на гибридных Kimi-моделях вместе
с DSPARK speculative decoding.

**Ссылка/дата.** [sgl-project/sglang#33037](https://github.com/sgl-project/sglang/pull/33037), 2026-07-31 (merged;
guard, запрещающий флаг); снят 2026-08-27 в [#34842](https://github.com/sgl-project/sglang/pull/34842) после фикса
аллокатора в PyTorch [#183489](https://github.com/pytorch/pytorch/pull/183489) (torch 2.13).

**Почему провалилось (цитата).** «Symmetric-memory allocations are per-forward, so an address taken from that pool
during graph capture is neither reserved for the graph's lifetime nor at the same offset on every rank. Under capture
this corrupts DSPARK speculative decoding: accept collapses to 1.000, or (worse) the server silently emits garbage
while reporting accept pinned at the ceiling, with no error.»

**Что это значит для нас.** Это самый опасный класс для нашей связки graph + DFlash2/MTP: адрес, взятый из пула
во время захвата, живёт не столько, сколько граф, и на разных рангах может быть разным. Симптом — **слишком хороший**
accept (1.000) или accept «в потолок» при мусорном тексте. У нас уже есть 100 % совпадение на копирующих фикстурах —
это нормально только там; если 1.000 появится на fresh/edit, первым делом проверять адресацию состояния в графе, а не
радоваться. Все писатели состояния при verify должны адресоваться по слоту (`req_pool_indices`), а не по позиции в
батче — см. [sglang#56623](https://github.com/sgl-project/sglang/pull/56623) (merged 2026-12-09) и разбор в
`docs/FRONTIER-SCAN.md`.

**Роадмап.** R8 (строка 47) — задерживает: граф + DFlash2 нельзя включать без проверки адресов и без «канарейки» на
accept. R2 (строка 41) — задерживает: 1.000 на широких фикстурах может быть ложью, а не победой.

---

## 4. Split-K GEMV варианты

### K1. atomicAdd split-K на 3090 при M=8: ноль ускорения и сломанный детерминизм

**Что пробовали.** `NBX_SPLITK=2` (split-K через `atomicAdd`) на RTX 3090 при 230 Вт для decode/verify M=8 на
Nanbeige4.3-3B Q4_K_M; рядом — 4-tile `qgemm_swiglu_q`.

**Ссылка/дата.** Инженерный корпус [lxe/inference-optimization, decode-gemv-split-k-sizing.md](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/decode-gemv-split-k-sizing.md),
запись проекта `nbx`: status **rejected**, 2026-12-09.

**Почему провалилось (цитата).** «RTX 3090 at 230 W, Nanbeige4.3-3B Q4_K_M M=8 spec verify: `NBX_SPLITK=2`
atomicAdd gave **no step speedup** (10.26 vs 10.21 ms/step) and **broke greedy determinism**; 4-tile
`qgemm_swiglu_q` regressed M=1 decode 140.3 -> 131.8 tok/s from 4x fewer blocks and register pressure». Там же общий
вывод: «a single global constant was wrong in every project that started with one»; лучший S зависит от GPU, формы и
числа независимых произведений в запуске.

**Что это значит для нас.** Это наш GPU и наш профиль (M=8 verify). Split-K с atomicAdd (а) не даёт шага на 3090 при
M=8, (б) ломает бит-в-бит детерминизм — а у нас паритетные гейты 4/4 и 0-ULP. Если split-K вообще, то только
детерминированные partial-буферы с фиксированным порядком суммирования (как `part[S][...]` + пост-ядро в dsx), и только
после профиля, показывающего недозагрузку SM (0.41 waves и т.п.).

**Роадмап.** R10 (строка 35) — задерживает: W31 по умолчанию не должен тащить split-K в GEMV-путь. Формально
«вне ростера» (это тактика ядер), но стоп-правило для R2: любой split-K в verify-пути — только детерминированный.

### K2. AVX2 split-K: 8–16 work units и barrier tail

**Что пробовали.** Добавить AVX2 split-K в CPU-MoE (`moe_mul1.cpp`), чтобы занять больше потоков на single-expert
GEMV; заодно AVX-VNNI ядро и переиспользование арен.

**Ссылка/дата.** [turboderp-org/exllamav3#683](https://github.com/turboderp-org/exllamav3/pull/683), 2026-12-06
(merged 2026-12-06 после переработки).

**Почему провалилось (цитата из мотивации).** «`split_k_ok` was restricted to AVX-512 VBMI, leaving AVX2 single-expert
GEMV with only 8–16 work units and severe barrier tail latency.» Мейнтейнер в треде: «I'm measuring some significant
regressions on AMD with these changes. Same thing with #688, where Clang produces worse code in a number of places...»
В итоге: «Okay, I worked this in along with a big refactor» — то есть в исходном виде не пошло, пошло только после
переработки.

**Что это значит для нас.** Split-K — не флаг, а размер под конкретную арку и форму; на малом числе work units он
добавляет barrier tail и регрессирует. Наши GEMV — CUDA, но вывод тот же: глобальная константа split-K неверна,
а выигрыш надо мерить на конкретной форме (K, N, M) и на конкретной карте.

**Роадмап.** «Вне ростера»: это про CPU-MoE ExLlama, не про наш CUDA-путь. Держим как правило для любых будущих
split-K экспериментов (R10).

### K3. Router GEMV (Triton ≤16 токенов + CuTe DSL gate GEMM): откат через 2 дня

**Что пробовали.** Заменить `torch.nn.functional.linear` в роутере MiniMax-M3 (fp32 веса, bf16 hidden) на fused
Triton GEMV для `num_tokens <= 16` и CuTe DSL gate GEMM иначе — с таблицей ускорений в PR.

**Ссылка/дата.** [NVIDIA/TensorRT-LLM#17451](https://github.com/NVIDIA/TensorRT-LLM/pull/17451), влит 2026-08-11;
реверт [NVIDIA/TensorRT-LLM#17590](https://github.com/NVIDIA/TensorRT-LLM/pull/17590), 2026-08-13.

**Почему провалилось.** Публичной формулировки нет: тело реверта — только «Revert ...», комментарии — боты CI.
**INFERRED**: откатили через два дня после вливания, то есть выигрыш из таблицы PR не подтвердился на CI/качестве
(иначе не откатывали бы). Это не доказательство конкретной причины — только сигнал «маленький GEMV для ≤16 токенов
не стал безусловной победой».

**Что это значит для нас.** Наш router при 44 строках — это уже не ≤16, и порог «GEMV vs GEMM» у нас другой; но
паттерн «GEMV для маленького M всегда быстрее» — неверен. Любой такой PR у нас должен нести замер на 16/31/44 и
KLD-гейт, иначе повторим откат.

**Роадмап.** «Вне ростера»; косвенно R2 (строка 41) — маршрутизация при `m*TOPK > NE` идёт в два прохода, и выбор
ядра роутера на этом размере надо мерить, а не наследовать.
---

## 5. CUDA graph + speculative decoding вместе

### C1. MTP/Eagle3 в одном worker'е: краш захвата generation-графов

**Что пробовали.** Объединить Eagle3 и MTP-eagle в один one-model worker (общий код/воркер для обоих типов
спекуляции) — [#12353](https://github.com/NVIDIA/TensorRT-LLM/pull/12353), влит 2026-06-04.

**Ссылка/дата.** [NVIDIA/TensorRT-LLM#15217](https://github.com/NVIDIA/TensorRT-LLM/pull/15217), 2026-06-10. Это
PR-реверт коммита `8e5d9e27bb`; сам PR закрыт без вливания, реверт прошёл коммитом (состояние PR — по API на 2026-12-14).

**Почему провалилось (цитата).** «The MTP-eagle / Eagle3 one-model worker merge (#12353) regresses the GB200 2-node
disagg perf-sanity gen-only test». Сигнатура: GEN-сервер (MTP, `num_nextn_predict_layers=1`) «crashes during executor
init while capturing the generation-phase CUDA graphs. All 4 gen ranks abort with exit code 134», в трейсе —
`_capture_generation_cuda_graphs` → `torch.cuda.synchronize()` → `CUDA error: unspecified launch failure`.

**Что это значит для нас.** Захват графов и spec-путь нельзя менять одним PR: у нас DFlash2/MTP ещё не в графе
(гейт `flash_dfl.cuh:796` не пускает в PP), и первое включение должно быть отдельным шагом с отдельным прогревом.
Краш на инициализации — не худший сценарий; хуже, когда граф захватывается, а состояния не те, что при eager (см. G3).

**Роадмап.** R8 (строка 47) — задерживает: batched DFlash2 в PP2 требует своего шага захвата, без объединения с
MTP-путём. R2 (строка 41) — задерживает: широкий verify под графом — это другой набор адресов и буферов.

---

## 6. Expert offload и prefetch

### E1. Prefetch перезаписал тензор текущего сплита (`alpha-0` в GDN)

**Что пробовали.** `ggml_backend_sched_prefetch_inputs` пишет host-копии входов следующего сплита заранее, пока
текущий сплит ещё считает — чтобы скрыть загрузку.

**Ссылка/дата.** [ggml-org/llama.cpp#33496](https://github.com/ggml-org/llama.cpp/pull/33496), 2026-12-01 (open, фикс;
issue #32994).

**Почему провалилось (цитата).** «ggml-alloc allocates those copies at the start of the next split, so a copy can share
memory with a host tensor that the current split still reads or writes. With the Hexagon backend the HTP split reads CPU
results in place from its host buffer, and the prefetch overwrote one of them (`alpha-0` in Qwen3.5's Gated DeltaNet,
overwritten by the copy of `q_conv_predelta-0`).»

**Что это значит для нас.** Любой prefetch (эксперты, корпус lookup, KV) должен проверяться на алиасинг с тензорами
**текущего** шага, особенно на GDN-тензорах (`alpha`, `conv`), которые живут в host-буферах. Это не «медленно» — это
тихо неверный текст. Канарейка: контрольная сумма host-буфера до/после prefetch на одном слое GDN.

**Роадмап.** «Вне ростера» (это баг llama.cpp), но прямое стоп-правило для R7 (строка 46): park/resume и prefetch
нельзя включать без такой канарейки.

### E2. Fused expert-reduce: «weird perplexity», откат

**Что пробовали.** Слить MoE `mul` + `(n_expert_used-1)*add` в одно ядро (expert reduce) ради 1–2 % TG на 4090.

**Ссылка/дата.** [ggml-org/llama.cpp#16857](https://github.com/ggml-org/llama.cpp/pull/16857), влит 2025-10-31;
реверт [ggml-org/llama.cpp#17100](https://github.com/ggml-org/llama.cpp/pull/17100), 2025-11-08.

**Почему провалилось (цитата).** «This kernel causes some weird perplexity behavior which I can't explain. I will need
to fix it before adding it back again». То есть даже автор не смог назвать причину — только симптом (перплексия).

**Что это значит для нас.** Наш MoE-путь при `m*TOPK > NE` идёт в два прохода; любая фузия/переупорядочивание
суммирования меняет numerics. Гейт — KLD/перплексия, а не только текст на копирующих фикстурах. Родственный
[llama.cpp#24855](https://github.com/ggml-org/llama.cpp/pull/24855) (2026-06-21): MoE-эксперты на MoltenVK дают мусор
после offload, корень — subgroup size; «I won't accept overriding subgroup size» — то есть платформенный обход не
приняли, чинили причину.

**Роадмап.** R2 (строка 41) — задерживает: широкий verify умножает строки и порядок суммирования; fused-reduce без
KLD-гейта запрещён. Формально «вне ростера».

---

## 7. Две GPU: pipeline parallel + speculative decoding

### P1. DSpark на PP: влит 23-09, откачен 24-09

**Что пробовали.** DSpark-драфтер на pipeline-parallel цели в aggregated serving: драфтер целиком на последней
стадии, ранние стадии получают черновики для следующего verify.

**Ссылка/дата.** [vllm-project/vllm#56956](https://github.com/vllm-project/vllm/pull/56956), merged 2026-09-23;
реверт [vllm-project/vllm#58484](https://github.com/vllm-project/vllm/pull/58484), merged 2026-09-24.

**Почему провалилось (из тела #56956 + тело реверта).** В #56956 перечислены грабли: broadcast черновиков по
PP-группе, «the broadcast is gated out of the no-op second call site when a speculator ran (double-posting misaligned
the recv FIFO and hung the pipeline)», и «the deferred PP post-update triton kernel never runs during warmup steps on
non-last ranks; its first mid-serving compile would deadlock against the in-flight NCCL broadcast». Реверт: «This
reverts #56956 which needs some more cleanup.»

**Что это значит для нас.** Наш план «DFlash2 на стадии 0, приём на стадии 1» — это тот же класс: широковещательная
передача черновиков/принятых токенов между стадиями, двойная отправка, прогрев Triton-ядер против in-flight NCCL.
Один и тот же шаг нельзя одновременно коммитить состояние на стадии 0 и ждать accept со стадии 1 без банка состояний
(см. P3/TRT #23574). Вливать только по частям: сначала транспорт, потом приём, потом графы.

**Роадмап.** R8 (строка 47) — задерживает: batched DFlash2 в PP2 начинается с транспорта, а не с batched-шага.
R9 (строка 48) — задерживает: «подтверждающий прогон upstream-разрыва» бессмысленен, пока PP+spec нестабилен в
апстриме.

### P2. MTP/ngram + PP>1: три разных падения, PP0-воркеры умирают

**Что пробовали.** Включить MTP speculative decoding с `--pipeline-parallel-size > 1` (и позже model-free ngram
драфтер с PP2).

**Ссылка/дата.** [vllm-project/vllm#49355](https://github.com/vllm-project/vllm/issues/49355), 2026-07-21 (open).

**Почему провалилось (из issue).** Заголовок: «MTP speculative decoding is broken with pipeline parallelism (PP>1) —
three distinct failures»; автор чинил по одному, каждый фикс открывал следующий. В комментарии 2026-09-05: «Same
failure with a model-free drafter, so it is not MTP specific. vLLM 0.28.0 ... Qwen3.5-122B-A10B, TP2 PP2,
`ngram_gpu` ... Config validation passes (no draft model to check), then the PP0 workers die».

**Что это значит для нас.** «В апстриме есть рабочий рецепт PP+spec» — неверно: даже ngram-драфтер без модели
падает. Наш PP2 — не исключение; любые оценки «DFlash2 в PP даст X» до фикса транспорта и состояний — фантазия.
Пока держим DFlash2 в PP выключенным (как сейчас) и не строим на нём R8-план.

**Роадмап.** R8 (строка 47) — задерживает сильнее, чем P1: нет готового транспорта, который можно скопировать.
R9 (строка 48) — задерживает: сравнивать не с чем.

### P3. Draft-only чекпойнт под PP: сервер стартует, приём почти нулевой

**Что пробовали.** Держать драфтер на последней PP-стадии и делить с целью входной эмбеддинг; для драфтеров без
`has_own_embed_tokens` (нативные MTP-головы Qwen3.5, Qwen3-Next, DeepSeek, GLM, MiMo, ERNIE, Step3.5) — ехать на
своём `embed_tokens`.

**Ссылка/дата.** [vllm-project/vllm#71719](https://github.com/vllm-project/vllm/pull/71719), merged 2026-12-12;
рядом — [NVIDIA/TensorRT-LLM#23574](https://github.com/NVIDIA/TensorRT-LLM/pull/23574), open 2026-12-08.

**Почему провалилось (цитата).** «With a draft-only checkpoint (#63128), the copy is never initialized: the server
starts without an error and almost every draft is rejected.» То есть ошибки нет, метрика accept просто низкая — и это
легко списать на «плохой драфтер». TRT #23574 добавляет второй механизм: «non-last PP stages compute candidate Mamba
states before the last stage determines how many tokens were accepted... a later microbatch could overwrite them before
the acceptance result arrived»; лечение — «a separate intermediate state bank for each in-flight microbatch» и
«stable address for CUDA graph replay».

**Что это значит для нас.** Наш DFlash2 в PP2 — ровно draft на одной стадии, accept на другой. Обязательные проверки:
(1) лог, какая стадия держит эмбеддинг и инициализирован ли он; (2) assert «accept > 0» на прогреве, иначе сервер
молча стартует с нулём; (3) банк состояний на in-flight микробатч + commit по accept; (4) стабильный адрес
index-буфера под CUDA-graph replay. Без этого получим и «нулевой accept», и «чужое состояние».

**Роадмап.** R8 (строка 47) — задерживает: это чек-лист, без которого batched DFlash2 в PP2 нельзя включать.
R9 (строка 48) — задерживает: наш upstream-gap PR должен включать эти проверки, иначе его вернут так же, как #58484.

---

## Три вещи, которые мы почти сделали и которые уже провалили другие

### 1. Подключить DFlash2 к стадиям PP2 «как есть» и ждать приёма

**Что мы собирались сделать.** Поставить драфтер на стадию 0, цель на стадию 1, гонять verify по 44 строкам,
принимать на последней стадии. Ровно это уже вливали и откатывали в vLLM: DSpark на PP влит 2026-09-23 и откачен
2026-09-24 («needs some more cleanup»), а 2026-12-12 там же чинили тихий случай, когда draft-only чекпойнт под PP
стартует без ошибки и почти все черновики отвергаются.

**Ссылка, которая должна остановить.** [vllm-project/vllm#71719](https://github.com/vllm-project/vllm/pull/71719)
(2026-12-12) + [vllm-project/vllm#58484](https://github.com/vllm-project/vllm/pull/58484) (2026-09-24).
Пока в логе нет строки «какая стадия держит эмбеддинг» и assert `accept > 0` на прогреве — не включать.

**Роадмап.** R8 (строка 47) — убивает «просто включить»; задерживает до чек-листа из P3.

### 2. Поднять ширину до 61, «раз 32/44 уже чисто»

**Что мы собирались сделать.** После фикса 33-й строки и 44 рабочих строк — идти к 64: «потенциально 61 строка».
Половина этого уже провалилась: в SGLang широкий verify уперся в захардкоженный `kMaxMTPDraftTokens = 4` и тихо
портил сжатое состояние (без ошибки, без NaN), а на нашем же sm_86 повторный замер Strata #8443 показал, что
persistent-ядра там не быстрее, а на 22–74 % медленнее.

**Ссылка, которая должна остановить.** [sgl-project/sglang#34189](https://github.com/sgl-project/sglang/pull/34189)
(2026-08-09) — «fails silently ... just wrong compressed state»; и комментарий persano 2026-12-07 в
[strata#8454](https://github.com/Niko1221/Strata/issues/8454) с замером на RTX 3090 (ре-тест
[strata#8443](https://github.com/Niko1221/Strata/pull/8443)): `pk_moe_q4` +22.3…+74.2 % времени на слой.

**Роадмап.** R2 (строка 41) и R10 (строка 35) — задерживают: каждый шаг ширины только с negative-тестом записи
состояния (W и W+1 дают один текст) и с KL на 16/32/64K, а не только с паритетом на коротких фикстурах.

### 3. Считать adaptive width по cost table или по энтропии логитов

**Что мы собирались сделать.** Выбирать ширину по таблице стоимости DFlash2 (как в QEngine) или по уверенности
модели (энтропия/маргин), чтобы «шире, когда неуверенно».

**Ссылка, которая должна остановить.** [vllm-project/vllm#73474](https://github.com/vllm-project/vllm/pull/73474)
(2026-12-10) — калибровка на нулевых dummy-токенах отправляет все токены в одного эксперта и завышает ширину;
[Niko1221/Strata#9396](https://github.com/Niko1221/Strata/pull/9396) (закрыт 2026-12-11) — энтропийный гейт дал
AUROC 0.42–0.54 на реальных циклах починки багов (сломанные патчи так же «уверены», как валидные).

**Роадмап.** R5 (строка 44) — убивает энтропию как сигнал и чужую cost table как основание; оставляет только
измеренную на PP2 кривую «принято/строка» (EMA по факту, а не по уверенности).

---

## Что не является тупиком (чтобы не выкинуть живое)

- **`closed` у QEngine ≠ отказ.** Публичный репозиторий получает один squash-коммит на релиз, PR закрывают после
  включения: «This is included in 2.3.0 ... The public repo gets one squashed commit per release, so I'm closing the PR
  here» — `bpx03` в [#124](https://github.com/bpx03/QEngine/pull/124), 2026-12-12. Поэтому #124 (lookup в PP) — не
  тупик, а уже влитое.
- **exllamav3 #630** закрыт «in favor of the collected branch, see #664» — механизм (deferred GDN rewind) не отвергнут,
  а собран в другом месте; см. `docs/FRONTIER-SCAN.md` §Свежие тупики п.4.
- **SGLang #34189/#34191, vLLM #71719, TRT #23574** — это фиксы, документирующие провал; сам провал был **до** них.
  Не читать «merged» как «идея работает без оговорок».
- **split-K не мёртв вообще.** В том же корпусе lxe на sm_86 детерминированный split 3/1 даёт 149.7 → 140.9 мкс на
  экспертном слое, а на V100 — 250 → 145 мкс. Мёртв **atomicAdd** и глобальная константа, не split-K как приём.

## Стоп-правила, выведенные из архива

1. Любой W > текущего (32/44) — сначала negative-тест: текст на W и W+1 совпадает на copy/edit/repeat, затем KL
   16K/32K/64K. Нет теста — нет ширины (W1, G2).
2. Любой prefetch (эксперты, корпус, KV) — канарейка на алиасинг с тензорами текущего шага, особенно GDN `alpha`/`conv`
   (E1).
3. Любой CUDA graph + spec — лог владельца эмбеддинга, assert `accept > 0` на прогреве, и «accept 1.000 на не-копирующей
   фикстуре» считается красным флагом, а не победой (G3, P3).
4. Любой split-K в verify — только deterministic partials с фиксированным порядком; `atomicAdd` запрещён (K1).
5. Любая смена default eviction/park/resume — opt-in, замер на R4-харнессе, не по одному трейсу (G1).
6. Любая cost table/порог — только свои замеры на PP2 23/17; таблица QEngine для TP2 не переносится (A3).

## Короткий список: ещё пять, без разбора

| Что | Ссылка | Дата | Почему в списке |
|---|---|---|---|
| Per-request cap на verified draft tokens — закрыт без вливания | [vllm#63151](https://github.com/vllm-project/vllm/pull/63151) | 2026-10-22 | причины публично нет; не считать «кап не нужен» — просто не дошли |
| Whole-graph compile (Inductor) портит KV-кэш: layout не тот, что ждут ядра; реверт #42129 | [vllm#64279](https://github.com/vllm-project/vllm/pull/64279) | 2026-10-28 | урок к graph+spec: на границе графа проверять layout, а не только адреса |
| Score-aware expert placement (EMA + min/max на слой) закрыт без вливания | [ktransformers#2064](https://github.com/kvcache-ai/ktransformers/pull/2064) | 2026-06-25 | публичного «почему» нет; сигнал, что эвристики placement не спешат брать |
| MoE-эксперты на MoltenVK: мусор после offload, обход через subgroup size не принят | [llama.cpp#24855](https://github.com/ggml-org/llama.cpp/pull/24855) | 2026-06-21 | offload ломается платформенно; чинить причину, не обходом |
| Переиспользовать hot-block cache QSA для MLA sysmem — «wasn't faster here and used up more VRAM» | [exllamav3#762](https://github.com/turboderp-org/exllamav3/pull/762) | 2026-12-14 | кэш горячих блоков не всегда переносится между механизмами |

## Источники (проверены 2026-12-14)

- SGLang: [#34189](https://github.com/sgl-project/sglang/pull/34189), [#34191](https://github.com/sgl-project/sglang/pull/34191),
  [#33037](https://github.com/sgl-project/sglang/pull/33037), [#34842](https://github.com/sgl-project/sglang/pull/34842),
  [#50118](https://github.com/sgl-project/sglang/pull/50118), [#50703](https://github.com/sgl-project/sglang/pull/50703),
  [#50156](https://github.com/sgl-project/sglang/pull/50156), [#56623](https://github.com/sgl-project/sglang/pull/56623).
- vLLM: [#56956](https://github.com/vllm-project/vllm/pull/56956), [#58484](https://github.com/vllm-project/vllm/pull/58484),
  [#49355](https://github.com/vllm-project/vllm/issues/49355), [#71719](https://github.com/vllm-project/vllm/pull/71719),
  [#73474](https://github.com/vllm-project/vllm/pull/73474), [#64279](https://github.com/vllm-project/vllm/pull/64279).
- TensorRT-LLM: [#15217](https://github.com/NVIDIA/TensorRT-LLM/pull/15217), [#17451](https://github.com/NVIDIA/TensorRT-LLM/pull/17451),
  [#17590](https://github.com/NVIDIA/TensorRT-LLM/pull/17590), [#23574](https://github.com/NVIDIA/TensorRT-LLM/pull/23574).
- llama.cpp: [#17100](https://github.com/ggml-org/llama.cpp/pull/17100), [#16857](https://github.com/ggml-org/llama.cpp/pull/16857),
  [#33496](https://github.com/ggml-org/llama.cpp/pull/33496), [#24855](https://github.com/ggml-org/llama.cpp/pull/24855).
- Strata: [#8454](https://github.com/Niko1221/Strata/issues/8454), [#8441](https://github.com/Niko1221/Strata/pull/8441),
  [#8442](https://github.com/Niko1221/Strata/pull/8442), [#8449](https://github.com/Niko1221/Strata/pull/8449),
  [#8450](https://github.com/Niko1221/Strata/pull/8450), [#8452](https://github.com/Niko1221/Strata/pull/8452),
  [#8443](https://github.com/Niko1221/Strata/pull/8443), [#9396](https://github.com/Niko1221/Strata/pull/9396).
- QEngine: [#120](https://github.com/bpx03/QEngine/pull/120), [#135](https://github.com/bpx03/QEngine/issues/135),
  [#88](https://github.com/bpx03/QEngine/issues/88), [#84](https://github.com/bpx03/QEngine/issues/84),
  [#124](https://github.com/bpx03/QEngine/pull/124).
- ExLlamaV3: [#683](https://github.com/turboderp-org/exllamav3/pull/683), [#762](https://github.com/turboderp-org/exllamav3/pull/762).
- Инженерный корпус: [lxe/inference-optimization, split-K sizing](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/decode-gemv-split-k-sizing.md).
- Блог: [fergusfinn.com, adaptive speculative decoding](https://fergusfinn.com/blog/adaptive-speculation/), 2026-06-22 —
  не тупик, но полезное предупреждение: «You don't know C» (кривую стоимости надо мерить на своём железе, а не брать
  из симулятора).

## Что осталось непроверенным

- **TRT #17590** (router GEMV): публичной причины реверта нет, только INFERRED; если понадобится — искать в commit
  message `8f04d3a`/внутреннем nvbug, не в PR.
- **KTransformers #2064**: закрыт без комментария (возможно, stale-бот), поэтому в подробные entry не включён;
  открывать заново только с замером на нашей модели.
- **vLLM #63151**: закрыт без вливания и без причины; не экстраполировать.
- **Strata #8443 на sm_86**: есть только микробенч (`native_grouped_parity --pk-only --bench`), end-to-end на 3090
  не мерили; вывод «persistent MoE медленнее» — по микробенчу.
- **Две GPU + spec в открытом коде**: ни один upstream не имеет стабильного рабочего рецепта PP+spec на 2 картах
  (vLLM #49355 open, TRT #23574 open, SGLang [#56623](https://github.com/sgl-project/sglang/pull/56623) — фикс).
  Это не «мы не нашли», это «его нет».
