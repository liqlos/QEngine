# REVIEW-EXTERNAL-128 — adversarial review ответа «у других 128, значит 45 неверно»

Дата: 2026-12-14 · `/home/aleksei/Projects/homelab/ai/qengine` @ `ccc820d`, только чтение + веб-сверка.
Рецензия: [FORENSIC-EXTERNAL-128.md](FORENSIC-EXTERNAL-128.md). Сверено: [seppia#75](https://github.com/sfumato-ai/seppia/pull/75) @ merge `3af020a0`, [Strata#8149](https://github.com/Niko1221/Strata/pull/8149) и HEAD `53f58154` (2026-12-14), vLLM/SGLang/llama.cpp docs, arXiv.

## Вердикт

**Ответ в основном честный и точный**: характеристики seppia #75 и Strata #8149 выдерживают сверку по коду, вывод «из чужого 128 не следует, что наш 45 неверен» обоснован. Три поправки: (1) решает не «suffix», а prefill-геометрия — suffix лишь ограничивает workload; (2) «45 — последняя чистая» в самом дереве уже не установлено ([FORENSIC-WIDTH-PARITY.md](FORENSIC-WIDTH-PARITY.md) §0/§6, лестница снята до фикса B1); (3) «ни один движок ≥96» не покрывает tree-верификацию, где в 2026 papers деревья на 256 узлов — обычный объект. На окончательный вердикт это не влияет.

## 1. seppia #75: characterization верна, но ключ — геометрия

Подтверждено по diff @ `3af020a0`:

- `k_suffix_wide_max_tokens = 127` ([suffix.h:17](https://github.com/sfumato-ai/seppia/blob/3af020a0da9a2bea5304a0fc37deb93ad785fae3/src/models/common/suffix.h#L17)); `wide_draft_tokens` default 0 ([draft.h:108](https://github.com/sfumato-ai/seppia/blob/3af020a0da9a2bea5304a0fc37deb93ad785fae3/include/seppia/draft.h#L108)), override только `SuffixHybridMixin` (`spec_helpers.h:374`) и inkling2 `SuffixDrafter`; `is_wide = wide_k >= 8` (`qwen4_spec.cpp:337,348`), `batch_tokens[0]=anchor`; m=1+k≤128. AIMD 16→32→64→127 / до 8 подтверждён тестом.
- Гейты: `temperature <= 0`, `!modifier.has_penalties()`, `wide_ckpt_bytes() <= snap_scratch_bytes`, `prefill_chunk_cap() > 8` (`qwen4_spec.cpp:307`). `run_wide_layers` → `run_layer(..., is_prefill=true, ...)` ([qwen4_forward.cpp:1684-1686](https://github.com/sfumato-ai/seppia/blob/3af020a0da9a2bea5304a0fc37deb93ad785fae3/src/models/qwen4/qwen4_forward.cpp#L1684-L1686)); голова — куски по 8 строк, early exit; несовпадение → checkpoint + replay. Всё как в доке.
- Паритет: 4 копирующих фикстуры, 0-diff — только в комментарии 7500270944, не в тесте; fresh non-copy 476.0 vs 483.3 tok/s и BF16 tie-break. Док передаёт это корректно.

**Suffix или prefill-ядро? Решает prefill-ядро.** `is_prefill=true` — один непрерывный чанк: вес читается один раз, строки почти бесплатны, форма ядер не зависит от m — поэтому 128 строк дают 0-diff и опыт не переносится на наш decode-шаг с независимыми строками. Suffix объясняет другое: wide включается лишь на длинном совпадении (и temp 0), т.е. 128 — не общая ширина. В §5 док сам пишет «Различие №1 — геометрия», но §0.1 и имя «Wide Suffix Verify» ставят suffix первым: в §0.1 первой фразой должно быть «128 строк есть, но это prefill-чанк, не decode-батч».

## 2. Strata: «128 только в roadmap» — подтверждено

- HEAD `53f58154` (2026-12-14): [window_limits.hpp:27](https://github.com/Niko1221/Strata/blob/main/engine/include/strata/kernels/window_limits.hpp#L27) — `static_assert` только {8,12,16,32,64}; [CMakeLists.txt:128-131](https://github.com/Niko1221/Strata/blob/main/engine/CMakeLists.txt#L128-L131) — `STRATA_WINDOW_MAX_T` только auto/8/12/16/32/64, 128 отвергается; auto → 64 (Blackwell-сборка), HIP 16, CUDA 8. `DraftPolicy::kMaxT = CostLearner::kMaxT = 64` (`draft_policy.hpp:86,189`, коммит `a653051ae`); T=64 = anchor + ≤63 черновиков.
- `STRATA_WINDOW_MAX_T=128` встречается только в теле [#8653](https://github.com/Niko1221/Strata/issues/8653) (2026-12-07: «Evaluate ... STRATA_WINDOW_MAX_T=128 ... with DFlash2 (#8480)»), закрыт 2026-12-08 как Done. В CMake и исходниках HEAD окна 128 нет; в 300 коммитах истории коммита про окно 128 не нашлось. Док точен.
- Мелочь: кавычки вокруг заголовка #8149 не буквальны; API-title — «[Engine] unified SM86 Qwen4-35B-A3B prefill, DFlash2 & Solo Wide-64 decode (>1,300 tok/s on 1x RTX 3090)». На вывод не влияет.

## 3. Слабое место: «45 — последняя чистая» уже не установлено

§0.3 и таблица §5 опираются на W64.md §3. Но [FORENSIC-WIDTH-PARITY.md](FORENSIC-WIDTH-PARITY.md) §0/§6 (та же дата, `ccc820d`) показывает: лестница 45→63 снята до фикса B1 — `k_moe_gu_g` имел `NT=4` и покрывал только 32 строки, а grouped MoE был путём по умолчанию. Для `e_w44` (45) даже m>32 не доказан; 49 и 64 шли с m>32 при этой дыре, так что их 0/4 — не доказательство численного предела. Итог: «потолок 45» до перезамера не доказан ни как numerics, ни как артефакт. Внешние PR его не трогают, поэтому §0.3 «наш вывод не опровергнут» надо сузить: «внешние PR не проверяли наш decode-шаг; статус 45 — на перезамере». На «owner claim не подтверждён» это не влияет.

## 4. Охват: tree-верификация пропущена

- Подтвердилось: vLLM — `num_speculative_tokens` 3/5/7/8/15, DFlash block−1=15, suffix default 8 / tree_depth 24 / «keep it moderate», #61738 «wide» = ≥7; DSpark — `num_speculative_tokens:7`, «121 → 128-токенный graph» и `max-num-seqs` default 128; SGLang — NGRAM 12, UNO «V ≥ B, V ≤ 128, V*K ≤ 2048», примеры Tree 8/32/8; llama.cpp — ngram `--spec-draft-n-max 64`.
- **Пропущено**: tree-верификация в 2026 papers легко превышает 96 строк. [FACT](https://arxiv.org/abs/2611.23463) — «fixed 256-node budget»; [The Budget Decides the Drafter](https://arxiv.org/abs/2612.04869) — «trees of hundreds of nodes», «256-node trees». Это общий (не suffix) verify, но с tree-маской, не линейной цепочкой. Поэтому «ни один движок не показывает рутинный замер per-request verify width ≥96» надо ограничить «для линейной цепочки / того же decode-шага», иначе фраза опровергается tree-верификацией.
- В vLLM `num_speculative_tokens: Field(gt=0)` — верхнего предела нет: 128 технически задаётся, но опубликованного замера нет. SGLang UNO V≤128 — граница валидации, не замер. «128 реально делают» = да, seppia (128 строк, prefill); как общий decode-verify — ни в vLLM/SGLang/llama.cpp, ни в 2026 papers не показано.
- Полезный довод: [Vega-Fafnir](https://arxiv.org/abs/2611.27554) — verifying 4 guessed tokens changes text у 60% промптов; near-tie перевороты при multi-token verify — общее явление, не наша экзотика.

## 5. Что поправить

1. §0.1/§5: вперёд — prefill-геометрия (`is_prefill=true`, одна цепочка), suffix — вторичный workload-гейт.
2. §0.4: не «нет такого факта», а «128-строчный verify есть у seppia (prefill, suffix, temp 0), но из этого не следует, что наш decode-шаг держит 128».
3. §0.3: «не опровергнут» → «внешние PR не проверяли; сам 45 — на перезамере (FORENSIC-WIDTH-PARITY)».
4. §4: ограничить «≥96» линейной цепочкой; сослаться на 256-node tree papers как на другой класс.
5. Заголовок #8149 — точный API-заголовок либо без кавычек.

## 6. Одной строкой

1) seppia описана верно; ключ — prefill-геометрия, не suffix. 2) Strata 128 — только roadmap, максимум 64. 3) Линейного 128-wide у vLLM/SGLang/llama.cpp нет; tree-верификация на 128–256 узлов у 2026 papers есть. 4) «Owner claim не подтверждён» справедливо; но «нет такого факта» и «45 не опровергнут» надо ослабить.
