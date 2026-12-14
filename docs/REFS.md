# REFS — внешние ссылки проекта (снимок 2026-12-14)

Один файл на все внешние ссылки: §1 — состояние upstream QEngine и гэп lookup; §2 — 12 статей, которые меняют решения;
§3 — PR и движки за последние 30 дней, сжатые до меняющих решение; §4 — вердикт по новизне и одна незанятая ниша;
§5 — реестр остальных ссылок (URL + дата, одна строка на артефакт). Проза — русская, таблицы — английские.
**Метки.** VERIFIED — проверено по первоисточнику (код, GitHub API, текст статьи) или лично 2026-12-14; INFERRED — наш
вывод или прогноз, первоисточником не подтверждён. Числа не перепроверялись: docker и GPU-задания запрещены.
**Даты.** Для PR/коммитов/статей — публикация или merge; для живых docs/кода и открытых issue — дата снимка 2026-12-14.
**Ссылок: 160 URL в 138 строках** (§1 — 7/6, §2 — 12/12, §3 — 23/21, §5 — 117/99, §4 — 1 inline). Исходные 12 файлов слиты сюда и удалены (docs/SUPERSEDED.md).

## 1. Upstream QEngine: что уже есть, что наше, почему upstream не воспроизводит lookup

Апстрим не двигался: последний тег `v2.3.0` = `df5f18d` (2026-12-13T07:17:38Z) и он же верхушка `main`; коммитов после
него нет, GitHub Release «QEngine 2.3.0» опубликован 2026-12-13T08:07:17Z (VERIFIED). Предыдущий тег `v2.2.0` = `ad5e020`
(2026-12-11). Rebase-риска нет; следующий тег — единственная точка переезда.

| fact | value | source |
|---|---|---|
| newest tag / tip | v2.3.0 = df5f18d, 2026-12-13T07:17:38Z | https://api.github.com/repos/bpx03/QEngine/tags |
| branches, commits after | only `main`; 0 commits after df5f18d | https://api.github.com/repos/bpx03/QEngine/commits?per_page=15 |
| GitHub Release | QEngine 2.3.0, published 2026-12-13T08:07:17Z | https://api.github.com/repos/bpx03/QEngine/releases/latest |
| delta v2.2.0→v2.3.0 | 60 files, +4383/−488 | `git diff --stat ad5e020 df5f18d` |
| fork delta vs v2.3.0 | 18 files in `src/` (+1517/−195), 6 in `server/` | `git diff --stat df5f18d..feat/w64-pp` |
| our PR #124 (lookup on PP) | closed, merged=false, squash-merged into 2.3.0; created 2026-12-11T18:52:42Z | https://github.com/bpx03/QEngine/pull/124 |
| our PRs | #125 corpus, #126 eviction order — both open | https://github.com/bpx03/QEngine/pull/125 , https://github.com/bpx03/QEngine/pull/126 |
| contradiction | прошлый снимок фиксировал «GitHub Releases = 0»; живой API отдаёт 1 релиз (published 08:07Z) — снимок был устаревшим; держим оба факта | https://api.github.com/repos/bpx03/QEngine/releases/latest |

**Что уже в v2.3.0, а не в форке (VERIFIED по коду и релиз-нотам).** `k_moe_dn_g`, персистентный конвейер `ppb`, ngram/lookup-
путь с `lk_budget` (результат нашего #124), DFlash2 и батчевый MTP (`QE_DF_BATCH`), кэш CUDA-графов по форме шага, а также
**адаптивная длина драфта DFlash2 0..7 по уверенности и цене ширины** (`FLASH_DFLASH_ADAPT`) и q6-таблица n-gram (PR #56).
Шесть из семи «наших» фич брифа — код upstream. **Fork-only:** широкая проверка 44/64 строки (`MAXM`/`MAXP`), бюджет строк
(`lkb::seg_rows`, `bg_after_step`), DFlash2 на последней стадии PP (WIP, по умолчанию выключен), корпус #125, порядок
выселения #126, `lk_shadow`, ops-мелочи и **распределение бюджета строк `lkb::alloc_rows`/`FLASH_PPB_EVROWS`** (§4).

**Почему upstream не воспроизводит lookup (VERIFIED, diff трёх коммитов).** В `df5f18d` число строк сегмента клампится
остатком `b.lim`, а `b.lim` после каждого шага сбрасывается в `k`, поэтому план `1+lmax` исполняется ровно один раз после
простоя:

```cpp
// src/flash/flash_pp.cpp @ df5f18d (v2.3.0), bg_task, stage 0
1137:  g.curlim.push_back(b.lim);
1138:  const int r0 = b.rows > 0 ? b.rows : bk_ + 1;
1139:  g.currows.push_back(std::max(std::min(r0, std::min(MAXP, b.lim + 1)), bk_ + 1));
1231:  b.lim = b.rem > 0 ? std::min(k, b.rem - 1) : k;   // после каждого шага
```

`b.lim` освежается планом (`b.lim = r.lim`, `:1014`) только когда слот полностью простоял. Форк заменяет это на
`lkb::seg_rows` (`src/lk_budget.h:114-119`), где `lim` выводится из `rows`, а не наоборот, — единственное функциональное
различие в решении о строках между release и миграцией. `edit`, c=1, 400 токенов, PP 23/17 (VERIFIED, `bench/w64/results/`):

| build | lookup off | lmax=8 | lk16 |
|---|---|---|---|
| release 2.3.0 | 315.51 | 315.71 (+0.06 %) | 323.71 (+2.6 %) |
| migration 68e7021 | 320.42 | 537.55 | 684.81 |
| fork 4a328d6 | 320.51 | 537.69 | 685.27 |

**Статус подтверждающего прогона.** (а) Патч R1 (убрать `b.lim + 1` в release, строка 1139) **не собран и не измерен**;
скрипт подтверждения готов, но не запускался (PLAN-STATUS §2.2, 2026-12-14) — ожидание «rows/step 3.00 → 17.00, 324 → ≈685
tok/s» это INFERRED, а не результат. (б) Миграция воспроизводит форк с точностью до шума (537.55/537.69 и 684.81/685.27):
перенос строкового бюджета сделан верно (VERIFIED). (в) Открытая квалификация: в логах стенда надо проверить отсутствие
строки `lookup drafts off (not supported by the pipeline stages)` — иначе часть сравнения шла без lookup-пути (INFERRED риск;
проверка не сделана).

## 2. Papers, которые меняют решения (12)

| # | paper (URL, date) | claim | number that matters | verdict |
|---|---|---|---|---|
| P1 | [expert-bytes](https://arxiv.org/abs/2610.34440), 2026-10-25 | step time = expert bytes / effective bandwidth + const; a wider pass pays only in a narrow band | «faster only from 5 to 8 tokens per pass, or never»; width predicted within one length in 10/12 configs | **AGAINST** W44 default |
| P2 | [SpecFit](https://arxiv.org/abs/2610.15417), 2026-10-11 | choose the verify subtree by predicted throughput; cost = nodes + per-layer expert union | +21.6 % / +7.0 % vs EAGLE-3 at equal cache; 1.97× / 1.72× vs vanilla; one 4090 24 GB run | **FOR** (union is the cost) |
| P3 | [HybridSpec](https://arxiv.org/abs/2611.04055), 2026-11-02 | one verify length must serve all requests; width cost measured per layer class | width cost +71 % from length 4 to 16, 12–18× faster growth than dense; 1.75–1.88× AR | **FOR** narrow + per-stage |
| P4 | [EVICT](https://arxiv.org/abs/2605.00342), 2026-05-01 | cut the draft tree before verify by a cost profile, not after | 1.21× vs EAGLE-3, up to 2.35× vs AR; cost profile offline, per-request | **FOR** cost-gated rows |
| P5 | [MoE-Spec](https://arxiv.org/abs/2602.16052), 2026-02-17 | fixed expert capacity per layer, drop the rare tail from verification | 10–30 % over EAGLE-3; single request; authors admit batch changes the tradeoff | **AGAINST** (lossy) |
| P6 | [Expert eviction](https://arxiv.org/abs/2611.15842), 2026-11-11 | price of lossy expert caching vs lossless farthest-future | any faster-than-LRU fixed policy costs ≥0.067 nats; lossless farthest-future copies 2.1× fewer experts, within 3.5 % of optimum | **NEUTRAL** (referee) |
| P7 | [Mind the Gap](https://arxiv.org/abs/2611.36722), 2026-11-26 | co-optimize layer partition offline and speculative length online under PP bubbles | +17.5 % token throughput vs SOTA PP serving; speculative length 5–6 in 91 % of rounds; 8×H100 | **AGAINST** (novelty) |
| P8 | [PipeAxes](https://arxiv.org/abs/2611.34615), 2026-11-25 | PP over PCIe with MoE, batch depth and row-group chosen by latency slack, no speculation | 23.3× vs Revisit-PP, 4.44× vs Fixed-4096; A800, 4090, 3090 in the stand | **FOR** (niche is empty) |
| P9 | [CurveK](https://arxiv.org/abs/2612.05252), 2026-12-03 | measure the throughput curve over lengths from accepted depths; pick its peak | beats the best fixed length in 17/21 greedy and 15/21 sampling settings | **FOR** measured table |
| P10 | [Cadence](https://arxiv.org/abs/2612.04294), 2026-12-02 | speculation is an externality: one request lengthens the step for all | at 112 requests/step default SD gives +13 % throughput but 26 % of requests regress (31.4 % in their trace) | **FOR** tasks/hour |
| P11 | [PackLoop](https://arxiv.org/abs/2611.30205), 2026-11-23 | under concurrency the unit of cost is the row, not the pass | 8 positions in a row take 1.37× the time of one; 8 single-position rows take 6.5× | **FOR** row-budget framing |
| P12 | [PaPaSpec](https://arxiv.org/abs/2611.37439), 2026-11-27 | run a parallel drafter on the second GPU concurrently with verification | 3.44–5.98× vs AR, +19–31 % vs DFlash; 2×H100, target not split | **AGAINST** (2-GPU story taken) |

**Сильнее всех противоречит плану P1 (expert-bytes):** его формальный результат говорит, что шире 5–8 токенов за проход ускорения
не даёт («or never»), а наш план по умолчанию — W44/W64; наш же оптимум W16 на холодной фикстуре (675/794 tok/s)
с ним согласуется. Новизне сильнее всех угрожает P7 (Mind the Gap): связка «спекулятивная длина × PP» уже занята, пусть и на 8 картах.

## 3. Открытые движки и PR: 30 дней (плюс exllamav3 #556 как фон), только меняющие решение

| date | ref (URL) | what to take |
|---|---|---|
| 2026-12-11 | [QEngine #124](https://github.com/bpx03/QEngine/pull/124) closed→v2.3.0 | lookup and corpus rows travel with the step; already in 2.3.0 — do not rewrite, verify our merge kept it |
| 2026-12-09 | [QEngine #120](https://github.com/bpx03/QEngine/pull/120) open | `FLASH_MTP_K` is a request ceiling; the law `MIN(req, min(cap, MAXP-1))` lives in one constexpr — our 32→64 changes the `MAXP-1` term |
| 2026-12-04 | [QEngine #56](https://github.com/bpx03/QEngine/pull/56) closed 12-13 | q6 n-gram table 51.8→39.0 GB host RAM; take if host RAM is the binding constraint |
| 2026-12-13 | [QEngine #135](https://github.com/bpx03/QEngine/issues/135) open | DFlash2 cost table is calibrated for TP2; PP2 is uncalibrated → recalibrate before trusting adaptive width |
| 2026-12-09 | [SGLang #56623](https://github.com/sgl-project/sglang/pull/56623) merged | verify/commit state must be addressed by slot, not batch position; our 44 rows vs 32 slots violates this by default — audit checklist |
| 2026-11-15 | [SGLang #50601](https://github.com/sgl-project/sglang/pull/50601) open | unfold GDN recurrence to H0: 1.11–1.24× on verify, removes `intermediate_ssm` 4.8–38 GB, no per-row snapshots |
| 2026-12-01 | [SGLang #54383](https://github.com/sgl-project/sglang/pull/54383) open | steps=0 must run decode kernels: verify 0.70+0.53 ms → decode 0.55 ms; upstream `k+1` state is exactly this case |
| 2026-11-22 | [SGLang #52233](https://github.com/sgl-project/sglang/pull/52233) open | prompt lookup inside DFlash replaces the block per request: same-step composition, not a global lookup-or-drafter choice |
| 2026-11-17 | [SGLang #51066](https://github.com/sgl-project/sglang/pull/51066) open | one fused kernel for state scatter (24 tiny launches → 1); our step is launch-bound at 44 rows across two stages |
| 2026-11-12→11-16 | [SGLang #50156](https://github.com/sgl-project/sglang/pull/50156) merged → [reverted #50703](https://github.com/sgl-project/sglang/pull/50703) | 66 files +5084/−199 reverted the same day: split our wide changes into separate PRs |
| 2026-12-04 | [vLLM #71719](https://github.com/vllm-project/vllm/pull/71719) merged 12-12 | drafter on the last PP stage; native MTP heads start silently with near-zero accept — the exact failure model for DFlash2-on-stage0 |
| 2026-12-05 | [vLLM #72115](https://github.com/vllm-project/vllm/pull/72115) + [#72049](https://github.com/vllm-project/vllm/pull/72049) open | early-exit suffix scan and launch grid by batch, not by max_model_len (512 blocks/req at 128k) — free lookup wins |
| 2026-12-10 | [vLLM #73474](https://github.com/vllm-project/vllm/pull/73474) open | three calibration bugs of adaptive verification (dummy run on zero tokens, forced monotonicity, missing graph widths); +30.9 % geomean when fixed |
| 2026-12-08 | [TRT-LLM #23574](https://github.com/NVIDIA/TensorRT-LLM/pull/23574) open | per-in-flight-microbatch state bank + commit on accept, validated at PP2×TP8 MTP2 224 tokens — exactly our 23/17+DFlash2 case |
| 2026-12-09 | [llama.cpp #34202](https://github.com/ggml-org/llama.cpp/pull/34202) open | draft graphs allocated in target compute buffers; «13 GB with MTP on Qwen4-35B-A3B» — a VRAM competitor at 24 GB |
| 2026-10-23 | [exllamav3 #556](https://github.com/turboderp-org/exllamav3/pull/556) in `dev` | `draft_max_rows = f(batch)`: 5×3090 sparse 8 rows 130.0 T/s → 128 rows 83.2; width is not a constant, sparse wants more rows |
| 2026-12-04 | [exllamav3 #660](https://github.com/turboderp-org/exllamav3/pull/660) merged 12-10 | direct-mapped hot-row n-gram cache over a 10.07 GiB table streamed from disk; cap the working set instead of all-in-RAM |
| 2026-12-12 | [Strata #9141](https://github.com/Niko1221/Strata/pull/9141) open | ITL budget for prefill + prefix CoW: 2×3090 190.9/238.3 tok/s, decode freeze 168.5→73.9 ms, 94 % cache reuse |
| 2026-12-11 | [Strata #9420](https://github.com/Niko1221/Strata/pull/9420) open | EP2 as an alternative to PP2: decode 68–76→70–84 tok/s, but prefill 23.28 vs 14.43 s — decode-only option |
| 2026-12-07 | [Strata #7861](https://github.com/Niko1221/Strata/pull/7861) closed | deferred GDN state R=8: the only honest 3090 number, 9.8264→7.7828 ms/step (1.26×), 20/64 exact strings → needs a 0-ULP gate |
| 2026-12-08 | [seppia #75](https://github.com/sfumato-ai/seppia/pull/75) merged | zero-VRAM wide suffix verify T=16..128: 10.8× on copying edits (2485.9 vs 231.0 tok/s) but 476.0 vs 483.3 on non-copying — width pays on copy workloads only |

Тупики и «не переизобретать»: ktransformers, mlc-llm и ninfer по нашему профилю (CUDA sm_86 + PP + spec) не двигались;
`closed` у QEngine не значит «отвергнуто» — публичный репозиторий получает один squash-коммит на релиз, PR закрывают после релиза.

## 4. Новизна: что ново, что нет, одна незанятая ниша

**Ново у нас (VERIFIED по коду и замерам).** (1) **Бюджет строк на стадию PP**: `lkb::alloc_rows` (`FLASH_PPB_EVROWS`)
делит 64-строчный бюджет запуска между сегментами по ожидаемым принятым токенам (водопад), вместо равной доли
`lkb::cap`; подтверждено с повторами: 945.3 против 770.9 agg tok/s (+22.6 %, 95 % CI [159.7, 174.8], Welch p<0.0001,
n=3+3, c=4, edit, паритет 4/4). (2) **Same-step composition** словарного lookup и MTP в одном широком батчевом шаге под PP —
узкая, но проверяемая претензия, пока не изолирована от (1). (3) **Judge-free agent A/B** (solved/hour, time-to-correct) —
применение, не идея.

| what looks new | already done | date |
|---|---|---|
| adaptive verify width by EMA accepted length | SGLang #21599 (merged) + docs `target_steps = clamp(round(ema)+1)` | 2026-04-20 |
| verify budget split across slots by survival/EV | vLLM Adaptive Verification docs; DFly/AngelSpec 2607.25852; LoopSeer 2612.10513; ForeSpark 2611.13442; D-cut 2607.14647; FACT 2611.23463 | 2026-07-16 … 2026-12-07 |
| expert-union-aware draft/tree selection | EcoSpec 2607.12696; EVICT 2605.00342; AcceptMoE 2608.02989; MoE-Spec 2602.16052 | 2026-02-17 … 2026-08-04 |
| eager drafter beside graphed verify | SGLang docs (draft stays eager); #51697 keeps CPU PLAN/COMMIT outside capture | 2026-11-20 |
| drafter on the last PP stage, relay outside the graph | vLLM #50514 (merged); SGLang #46320, #41801 | 2026-09-05 |
| lookup/dictionary drafts under PP | SGLang NGRAM #22203 + `ngram_worker.py` (`pp_proxy_tensors`); llama.cpp `-lcs` | 2026-04-07 |
| dictionary + MTP in one step | vLLM #60615 (`ngram_lookup` over MTP) | 2026-10-08 |
| solved tasks/hour as the metric | milabench `swebench.py`; Hibana 2611.10469 | 2026-11 |
| adaptive DFlash2 length 0..7 in our engine | upstream QEngine v2.3.0 release notes (`FLASH_DFLASH_ADAPT`) | 2026-12-13 |
| 2-GPU story «drafter on the second card» | PaPaSpec 2611.37439 | 2026-11-27 |

**Незанятая ниша: бюджет строк на стадию PP.** Свободна по документам, а не «не нашли»: vLLM Adaptive Verification
прямо пишет «Not supported with … pipeline parallelism (cost curves and confidences exist only on the last rank)»
[vLLM AV](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/); SGLang #41801 релеит одну
конфигурацию на все стадии; все опубликованные аллокации (vLLM AV, DFly, LoopSeer, ForeSpark, D-cut, FACT) делят
бюджет **между запросами внутри одной стадии**. Поиск `water_fill`/row budget по коду обоих движков — 0 совпадений
(search/code обоих движков, проверка автора обзора 2026-12-14).

**Что сделает публикуемым.** (1) Раздельные `T0(W)`, `T1(W)` и неконстантное отношение на W∈{8,16,32,64} — сейчас в
профиле только общая цена `10.71 + 0.424·rows` мс (R² 0.93). (2) Формула аллокации: EV-пропорционально → water-filling по
предельной цене строки на стадии, с ценой экспертных байтов по медленной ноге x4. (3) A/B equal share / EV / water-filling
при c=1 и c=4, по 12 прогонов на арм для MDE 6 % (сейчас n=3, но эффект +22.6 % уже с CI). (4) Агентская метрика: tasks/hour на ≥100 задач
на арм — при 16 задачах ширина дала +6.2 %, в пределах шума. (5) Рамка против трёх опубликованных per-request
аллокаторов и двух явных запретов PP. (6) Артефакт: образ, конфиг и disclosed предел «32 строки — граница корректности,
на 33-й строке выходной текст неверен». **Что убьёт результат:** если прирост EVROWS держится только на копирующих фикстурах
(edit/repeat), это результат про copy-нагрузку, а не про стадии — нужны `fresh`/`tool` и c=1.

**Противоречия, которые держим в голове.** (а) seppia #75 даёт 10.8× на копирующих правках, а наш агентский goodput —
+6.2 % (1973 → 2096 tasks/hour): ширина не переносится с копирующей фикстуры на агентскую нагрузку; оба числа верны,
сценарии разные. (б) P1 (expert-bytes) формально утверждает, что шире 5–8 токенов за проход не быстрее — прямой
контраргумент к W44/W64 по умолчанию; наш оптимум W16 на холодной фикстуре (675/794 tok/s) с ним согласуется.

## 5. Реестр остальных ссылок

| group | date | ref (URL) | role / take |
|---|---|---|---|
| upstream | 2026-12-11 | https://github.com/bpx03/QEngine/commit/ad5e02082128cece054b9bf25c8691f8a26fa4a4 | v2.2.0 tip, baseline for the 60-file delta |
| upstream | 2026-12-13 | https://github.com/bpx03/QEngine/pull/133 | open: `QE_MOE_TOPK=16` + norm calibration; avoid TOPK16 on 2×3090 unmeasured |
| upstream | 2026-12-13 | https://github.com/bpx03/QEngine/pull/132 | open: steer rank-2 combine (sidecar, opt-in) |
| upstream | 2026-12-09 | https://github.com/bpx03/QEngine/pull/119 | open: documents confidence-gated draft count + `FLASH_CARD_CAL` |
| upstream | 2026-12-09 | https://github.com/bpx03/QEngine/pull/97 | open: lazy VMM peer access + local fallback (P2P aperture) |
| upstream | 2026-12-14 | https://github.com/bpx03/QEngine/issues/77 https://github.com/bpx03/QEngine/issues/84 https://github.com/bpx03/QEngine/issues/88 https://github.com/bpx03/QEngine/issues/121 | open issues on our exact config: 2×3090 Qwen4, `FLASH_KV=ram`+PP, cost table per card class, DFlash2-off costs 17 % on 16 GB |
| upstream | 2026-12-14 | https://github.com/bpx03/QEngine/tree/main/docs | advanced/benchmarks/formats/hardware/convert + `models/qwen4-35b-a3b.md` (checkpoint table, KL, D3) |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/7815 | closed: grouped verify T=16, 4 KB param budget — arithmetic only, code unnecessary |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/7823 | closed: slot-grouped GDN conv1d, 0.56→0.09 ms on 5090, parity — no SM86 gain |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/7850 | closed: QSA direct indexing + grid cap, 1.37→0.37 ms on 5090 — take the rule only |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/7857 | closed: fixed-layout batch graphs, 189→1 captures, +10.7 % e2e on 5090 |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/7879 | closed: 64-slot QSA decode attn, 5.05× on 3090 microbench, no-op at n_q≤8 |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/8149 | closed: Solo Wide-64 sm_86 + fused 2-session; 3090 edit 1319.0 tok/s; 4 correctness bugs — do not port the patch |
| strata | 2026-12-09 | https://github.com/Niko1221/Strata/pull/8737 | closed: MTP 2-tier vocab +1.3…3.7 % on 3090; dual/cond graph −13…19 % on 3-card PHB |
| strata | 2026-12-10 | https://github.com/Niko1221/Strata/pull/8860 | closed: consolidated stack, includes all 5 commits of #8725 verbatim |
| strata | 2026-12-07 | https://github.com/Niko1221/Strata/pull/8211 | closed but shipped opt-in (`STRATA_NV8211=1`) in 0.1.76; 106 commits, 3090 b32 crashes — opt-in template |
| strata | 2026-12-09 | https://github.com/Niko1221/Strata/pull/8725 | closed, not merged: Wide-64 CUDA verify 22.011→11.730 ms/window, 10.047 in triple stack; absent from `main` |
| strata | 2026-12-11 | https://github.com/Niko1221/Strata/pull/9396 | closed: logit-entropy adaptive verify refuted, AUROC 0.42–0.54 on bug-fix loops |
| strata | 2026-12-12 | https://github.com/Niko1221/Strata/pull/9488 | open: exact `gdn_ab_multi` kernels for 7–8-token windows |
| strata | n/d (снимок 2026-12-14) | https://github.com/Niko1221/Strata/releases/tag/v0.2.28 | release notes: #8211 opt-in, ~13 % decode on RTX PRO 6000, kept off until answers are identical |
| strata | 2026-12-14 | https://github.com/Niko1221/Strata/issues/2637 https://github.com/Niko1221/Strata/issues/5147 | drafter on the last card without stage 0; pipeline prompt-read hang (`--pipeline-windows`) |
| strata | 2026-12-14 | https://github.com/Niko1221/Strata/issues/3702 https://github.com/Niko1221/Strata/issues/8707 | graph-capture OOM and largest-first graph eviction (`capture_oom_`) |
| strata | 2026-12-14 | https://github.com/Niko1221/Strata/issues/8454 https://github.com/Niko1221/Strata/issues/9067 https://github.com/Niko1221/Strata/issues/9128 | deferred items; 2-GPU DFlash2 data corruption and `dense_i8_tc_mmvq` bug at T=8 |
| vllm | 2026-12-14 | https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/ https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/ | AV: survival-score slots, global budget, full cudagraphs, PP unsupported; dynamic SD: static `[[bs_lo,bs_hi,K]]`, auto-off on MoE DP>1 |
| vllm | 2026-12-14 | https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/ | GPU answer corpus 1M tokens + adaptive verification per match length |
| vllm | 2026-12-14 | https://docs.vllm.ai/en/latest/configuration/optimization/ https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/dfly.md | chunked prefill defaults; DFly treats verification as shared batch-level resource |
| vllm | 2026-06-30 | https://github.com/vllm-project/vllm/pull/47131 | D-cut adaptive verify depth with batch-coordinated selection |
| vllm | 2026-09-05 | https://github.com/vllm-project/vllm/pull/50514 | merged: drafter only on last PP stage, aux hidden states via `IntermediateTensors` |
| vllm | 2026-09-20 | https://github.com/vllm-project/vllm/pull/57817 | rejects `ngram_gpu` under PP (contrast with SGLang) |
| vllm | 2026-10-08 | https://github.com/vllm-project/vllm/pull/60615 | `ngram_lookup` over MTP, +28 % copy-heavy, single request, no PP |
| vllm | 2026-10-20 | https://github.com/vllm-project/vllm/pull/62682 | budgeted ASD: per-request regret budget for greedy verification |
| vllm | 2026-12-01 | https://github.com/vllm-project/vllm/pull/70988 | ShortConv/SSM state out of hybrid KV manager into BF16 ring-4 pool |
| vllm | 2026-12-05 | https://github.com/vllm-project/vllm/pull/72035 | `rtx_3090_2x` recipe for Qwen4-35B-A3B; `docker_shm_size: 4g` |
| vllm | 2026-12-06 | https://github.com/vllm-project/vllm/pull/72130 | packed hybrid block size for Qwen4Exp: 2112 vs 3776 tokens, 49–153 MiB/request loss |
| vllm | 2026-10-07 | https://github.com/vllm-project/vllm/issues/60414 | asks for SLO-attainment and output-token goodput |
| vllm | 2026-11-11 | https://github.com/vllm-project/vllm-ascend/pull/21594 | anchor-union routing for DSpark/DFlash (union applied to routing, not row choice) |
| sglang | 2026-12-14 | https://docs.sglang.io/docs/advanced_features/adaptive_speculative_decoding https://docs.sglang.io/docs/advanced_features/speculative_decoding | `target_steps = clamp(round(ema)+1)`, alpha 0.2, warmup 10, tier slicing; draft stays eager, verify can be graphed |
| sglang | 2026-12-14 | https://docs.sglang.io/docs/advanced_features/pipeline_parallelism.md https://docs.sglang.io/docs/advanced_features/server_arguments.md | dynamic chunk vs PP bubbles; schedule policies `fcfs/lpm/hrrn/shortest-prefill-first` |
| sglang | 2026-12-14 | https://github.com/sgl-project/sglang/issues/23705 | roadmap: adaptive not closed for STANDALONE, NGRAM, DFlash |
| sglang | 2026-12-14 | https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/adaptive_spec_params.py https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/ngram_worker.py | EMA policy code; `draft_forward_extend(..., pp_proxy_tensors=...)` — lookup passes through PP plumbing |
| sglang | 2026-04-20 | https://github.com/sgl-project/sglang/pull/21599 | merged: EMA steps + `SpecRuntimeState` tier pool (graphs by tier) |
| sglang | 2026-04-07 | https://github.com/sgl-project/sglang/pull/22203 | merged: external corpus for NGRAM, several suffix automata, HTTP add |
| sglang | 2026-04-24 | https://github.com/sgl-project/sglang/pull/23629 | closed without merge: adaptive spec for ngram |
| sglang | 2026-09-14 | https://github.com/sgl-project/sglang/pull/24596 | closed without merge: adaptive verify length for DFlash (4/8/12/16) |
| sglang | 2026-06-12 | https://github.com/sgl-project/sglang/pull/28045 | throughput-aware policy: profile draft/verify/extend cost at start |
| sglang | 2026-07-19 | https://github.com/sgl-project/sglang/pull/31716 | context-aware routing (cost-aware alternative to EMA) |
| sglang | 2026-09-30 | https://github.com/sgl-project/sglang/pull/41801 | adaptive spec under PP: last stage decides, one config relayed to all stages; TP2×PP2, 74.1→83.6 tok/s |
| sglang | 2026-10-06 | https://github.com/sgl-project/sglang/pull/42687 | `-external-sam-budget` for the external corpus |
| sglang | 2026-10-24 | https://github.com/sgl-project/sglang/pull/46320 | EAGLE3 under PP via auxiliary hidden-state relay |
| sglang | 2026-11-20 | https://github.com/sgl-project/sglang/pull/51697 | keep draft eager; CPU PLAN/COMMIT and selector outside draft capture |
| sglang | 2026-12-04 | https://github.com/sgl-project/sglang/pull/55442 | D-cut for DFlashWorkerV2: rectangular `[bs, K_batch]`, graph-compatible, lossless |
| sglang | 2026-12-06 | https://github.com/sgl-project/sglang/pull/55759 | fixes `pp_proxy_tensors` for MTP and UNO workers |
| sglang | 2026-12-08 | https://github.com/sgl-project/sglang/pull/56294 | accept-length distribution policy instead of batch mean |
| other-eng | 2026-12-14 | https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#L164 | `-lcs`/`--lookup-cache-static`, `ngram-mod`, `draft-dflash2` in spec types |
| other-eng | 2026-12-07 | https://github.com/ggml-org/llama.cpp/issues/34007 | request: static lookup tree with confidence gating as a drafter |
| other-eng | 2026-12-13 | https://github.com/ggml-org/llama.cpp/pull/34389 | closed: graph capture on the receiving GPU is unnecessary with `CUDA_SCALE_LAUNCH_QUEUES=4x` |
| other-eng | 2026-12-13 | https://github.com/ggml-org/llama.cpp/pull/34631 | up to 4 executable graphs per chunk when `cudaGraphExecUpdate` fails |
| other-eng | 2026-12-07 | https://github.com/NVIDIA/TensorRT-LLM/pull/23520 | fuse token + embedding exchange into one NCCL all-gather at PP2 (−27.9…28.6 % median latency) |
| other-eng | 2026-12-04 | https://github.com/turboderp-org/exllamav3/pull/630 | closed in favour of #664: TP sparse draft head + deferred GDN rewind are collected elsewhere |
| bench-model | 2026-12-14 | https://github.com/kvcache-ai/ktransformers/pull/2317 | MXFP4 MoE at qlen 2..16; all 95 PRs are off our CUDA sm_86 + PP path |
| bench-model | 2026-12-14 | https://github.com/Neroued/ninfer/pull/337 https://github.com/Neroued/ninfer/pull/365 | attach DFlash2 components to v3 artifacts; device fill on verify widths — no PP |
| bench-model | 2026-12-14 | https://github.com/Neroued/ninfer/pull/300 | self-declared RFC «Not for merge», closed by the author |
| bench-model | 2026-11 | https://github.com/mila-iqia/milabench/blob/main/benchmate/benchmate/benchserve/swebench.py | SWE-bench Verified quick 50/full 281 via the official harness; `solved_per_hour`, `agent_hours`, Wilson |
| bench-model | 2026-12-11 | https://github.com/llm-d/llm-d-benchmark | k8s harness, treatments, Prometheus reports, per-task eval containers |
| bench-model | 2026-12-14 | https://github.com/SWE-bench/SWE-bench | deterministic per-instance tests — the judge-free basis |
| bench-model | 2026-12-14 | https://github.com/triton-inference-server/perf_analyzer/blob/main/genai-perf/docs/goodput.md | SLO-based goodput calculator (latency, not correctness) |
| bench-model | 2026-03-13 | https://llm-d.ai/blog/predicted-latency-based-scheduling-for-llms | production scheduling by predicted replica latency |
| bench-model | 2026-12-12 | https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine https://huggingface.co/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine | checkpoint cards A-KF / A-INT6, created 2026-12-06, last modified 2026-12-12, 100 files each |
| paper | 2026-07-14 | https://arxiv.org/abs/2607.12696 | EcoSpec — union-aware draft selection, 1.62×, batch 1 |
| paper | 2026-11-21 | https://arxiv.org/abs/2611.28550 | CCAMoE — cache-only drafting + cost-aware draft length, 2.33× latency |
| paper | 2026-12-09 | https://arxiv.org/abs/2612.14885 | Ferry — lossless batched MoE offload, 1.18–2.95×, batch 1–32 |
| paper | 2026-10-26 | https://arxiv.org/abs/2610.34721 | PSR — prefetch-steered routing, 2.2–2.3× at 50 % residency; lossy by construction |
| paper | 2026-10-28 | https://arxiv.org/abs/2610.38981 | Why-SD — union of experts predicted with <4 % error; MoE layers 33 % of step time |
| paper | 2026-10-09 | https://arxiv.org/abs/2610.13778 | ReplaySSM — rollback as a pointer op, 1.20–1.47× at batch 256 |
| paper | 2026-12-07 | https://arxiv.org/abs/2612.11575 | SamePath — bit-identical inference incl. SD and parallelism (reproducibility gate) |
| paper | 2026-11-10 | https://arxiv.org/abs/2611.13442 | ForeSpark — joint draft+verify budget per request, 1.77× over DSpark |
| paper | 2026-11-28 | https://arxiv.org/abs/2611.38572 | AdaTree — serving-aware tree construction, one RTX Pro 6000 |
| paper | 2026-10-28 | https://arxiv.org/abs/2610.38968 | TableTune — measured draft-length tables; vLLM MoE table loses up to 18 %, tuned 3 % |
| paper | 2026-11-29 | https://arxiv.org/abs/2611.39543 | SplitVerify — exact CPU verify; CPU reads KV 6–12× faster than PCIe moves it |
| paper | 2026-11-28 | https://arxiv.org/abs/2611.38629 | JS² — JCT not tok/s; SD degrades under high concurrency |
| paper | 2026-11-08 | https://arxiv.org/abs/2611.11533 | Ostinato — CPU-GPU MoE for local agents, 4×4090D, up to 8 sessions, 1.36–3.83× |
| paper | 2026-11-03 | https://arxiv.org/abs/2611.04794 | Bevy — runahead across concurrent requests, 3.46× over llama.cpp |
| paper | 2026-12-01 | https://arxiv.org/abs/2612.01990 | RIVET — training-free lossless self-spec for MoE, 1.55× |
| paper | 2026-12-09 | https://arxiv.org/abs/2612.14381 | CARTA — admission, context compaction, cache eviction for agent sessions |
| paper | 2026-09-18 | https://arxiv.org/abs/2609.22471 | expert coactivation — router design raises coactivation, +21 % throughput; needs training |
| paper | 2026-11-05 (ID says 12) | https://arxiv.org/abs/2612.06332 | CoRe-Draft — cost model admits it ignores SSM layers (our GDN gap) |
| paper | 2026-07-16 | https://arxiv.org/abs/2607.14647 | D-cut — adaptive verification depth, batch-coordinated |
| paper | 2026-11-17 | https://arxiv.org/abs/2611.23463 | FACT — confidence-guided fixed 256-node budget, 1.46→2.02× on HumanEval |
| paper | 2026-07-28 | https://arxiv.org/abs/2607.25852 | AngelSpec — DFly: verification as shared batch-level resource |
| paper | 2026-12-07 | https://arxiv.org/abs/2612.10513 | LoopSeer — slots allocated globally across requests by survival score |
| paper | 2026-12-02 | https://arxiv.org/abs/2612.03838 | MiniMesh — PP=3 and K+1 verification over Thunderbolt 4 (consumer asymmetric links) |
| paper | 2026-08-04 | https://arxiv.org/abs/2608.02989 | AcceptMoE — verifier-side expert selector; union size as a separate cost metric |
| paper | 2026-11-07 | https://arxiv.org/abs/2611.10469 | Hibana — agentic tasks/hour as the primary metric (+3.4× on DGX Spark) |
| paper | 2024 (OSDI’24) | https://arxiv.org/abs/2403.02310 | Sarathi-Serve (OSDI’24) — chunked prefill, stall-free batching, TBT/TTFT tradeoff |
| paper | 2026-08-21 / 2026-11-30 | https://arxiv.org/abs/2608.20743 https://arxiv.org/abs/2611.40667 | two surveys: multimodal SD; diffusion/flow-matching (SD is one section) — SD-for-serving survey does not exist |
| paper | 2026-08-25 / 2026-12-09 | https://arxiv.org/abs/2608.24004 https://arxiv.org/abs/2612.14598 | AgentSpec (SD for batch agent inference); VistaSpec (SD degradation in long multimodal agents) |
| paper | 2026-10-22 / 2026-12-09 | https://arxiv.org/abs/2610.30644 https://arxiv.org/abs/2612.15798 | acceptance does not decay with position; QuettaSim heterogeneous agent clusters |
| paper | 2026-11 / 2026-08 | https://arxiv.org/abs/2611.23558 https://arxiv.org/abs/2608.00101 | Duru (fairness, p99 slowdown −44.4 %); Agentic Coding in the Wild (7.4M users, KV hit 90 % inside a turn) |
| paper | 2026-10-01 | https://arxiv.org/abs/2610.01108 | AgSpec — retrieval-SD for coding agents with session/workspace/global corpus |
