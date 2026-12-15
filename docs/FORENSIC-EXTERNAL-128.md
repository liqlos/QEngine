# FORENSIC-EXTERNAL-128 — «128» у seppia #75 и Strata #8149 не равно нашему verify width

Дата: 2026-12-14 · `/home/aleksei/Projects/homelab/ai/qengine` @ `ccc820d` · только чтение, без GPU.
Первоисточники: [seppia#75](https://github.com/sfumato-ai/seppia/pull/75) (merged 2026-12-08), [комментарий автора](https://github.com/sfumato-ai/seppia/pull/75#issuecomment-7500270944), [diff](https://github.com/sfumato-ai/seppia/pull/75.diff); [Strata#8149](https://github.com/Niko1221/Strata/pull/8149), [комментарий Zachary](https://github.com/Niko1221/Strata/pull/8149#issuecomment-7440116446), [коммит a653051ae](https://github.com/Niko1221/Strata/commit/a653051aedbb93dd99473d8bbc6ad23461bb65f6), [#8211](https://github.com/Niko1221/Strata/pull/8211); [vLLM docs](https://docs.vllm.ai/en/stable/features/speculative_decoding/), [suffix blog](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2), [DSpark AV](https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification), [AMD blog](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus), [vllm#61738](https://github.com/vllm-project/vllm/issues/61738), [SGLang docs](https://docs.sglang.io/docs/advanced_features/speculative_decoding), [llama.cpp docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md), [Strata#8653](https://github.com/Niko1221/Strata/issues/8653).

## 0. Вердикт

1. **У seppia «T=128» — не width нашего verify.** Это Wide Suffix Verify: 1 якорь + до 127 суффиксных черновиков, один **prefill-образный** forward по одной непрерывной цепочке (m≤128 строк) с чекпойнтом состояния и replay принятого префикса. Черновики — только `SuffixIndex` (своя история + корпус).
2. **У Strata заявлена ширина 64, не 128:** Wide-64 (T=16..64) — окно `Verifier::record_window(T)` в decode-пути, 1 якорь + до 63 suffix-черновиков. Это тот же класс, что наш decode-verify, но со своими wide-ядрами и максимумом 64. «128» у Strata — только пункт roadmap «evaluate `STRATA_WINDOW_MAX_T=128`».
3. **Наш вывод «45 rows — последняя чистая ширина» не опровергнут.** Он про m-инвариантность наших decode-ядер (`W64.md` §3). Ни один из двух PR не проверял 128 строк нашим decode-шагом с нашим паритетом.
4. В vLLM/SGLang/llama.cpp не нашлось опубликованного замера «рутинной» per-request verify width ≥96. 128 в vLLM-блоге — размер CUDA-graph bucket по **сумме токенов батча** и дефолт `--max-num-seqs`; у SGLang 128 — только верхняя граница `V` для UNO tree, не замер.

## 1. seppia #75: что такое T=128

- Заголовок PR: «zero-VRAM wide suffix verify with AIMD window (T=16..128)». T — размер окна-черновика: `SuffixAimd` 16→32→64→127 (вверх при `accepted*4 ≥ proposed*3`), вниз до 8; `k_suffix_wide_max_tokens = 127`.
- В `run_spec_decode`: `wide_k = drafter.wide_draft_tokens(...)`; `is_wide = wide_k >= k_max_decode_m` (8); `batch_tokens[0] = anchor`, `batch_tokens[1..wide_k] = drafts`; `m = wide_k + 1 ≤ 128`. **Rows per forward = m ≤ 128 = 1 anchor + ≤127 drafts.** При `wide_k < 8` — старый узкий путь (m≤8), не тронут.
- Широкий путь только при `temperature ≤ 0`, `!modifier.has_penalties()`, `wide_ckpt_bytes() <= snap_scratch_bytes`, `prefill_chunk_cap() > 8`. «Zero-VRAM» = чекпойнт в уже существующий `snap_arena` (`copy_wide_checkpoint`), без новой памяти.
- **Черновики — только suffix.** Виртуальный `Drafter::wide_draft_tokens` по умолчанию возвращает 0; его переопределяют только `SuffixHybridMixin` и inkling2 `SuffixDrafter`. Это `SuffixIndex.lookup_wide`: Tier 1 — история слота (включая промпт), Tier 2 — корпус (`--suffix-corpus-path`), ключ hash3, обратное расширение до 64, ≤16 ties, продолжение голосованием большинством до 127; гейт `is_strong()` + `count ≥ 8`. MTP/DFlash2 в wide-раунде не участвуют (в hybrid wide-драфты тоже только suffix).
- **Что принимает.** `verify_wide_round` → `run_wide_layers(batch_tokens, round_pos, slot 0, ...)`; внутри `run_layer(..., is_prefill=true, ...)` по всем m строкам, `pos0`, `prefill_scratch`, точные позиции через `rope_pos_delta`. Голова (LmHead + LogitModifier + TokenConstraint + argmax) режется на куски `k_max_decode_m = 8` строк по существующему `dev_logits`, **early exit на первом несовпадении**: принят префикс r, где argmax(row r) == batch_tokens[r+1]; токен несовпадения (`next_tok`) — бонус. Строка 0 (anchor) даёт следующий токен.
- **Commit.** `accepted == k_draft` → rollback/replay не нужен. Иначе `copy_wide_checkpoint(false)` и replay только принятого префикса (`replay_wide_accepted`: n≤8 → `run_decode_impl`, иначе `run_wide_layers(need_final_h=false)`). AIMD обновляет `drafter.on_wide_round(k_draft, out.accepted)`.

## 2. Текст-паритет seppia (комментарий от 2026-12-08)

- **Да**, для wide-раундов заявлен text-parity: «Every copy-edit run is checked character-for-character against plain non-speculative greedy decoding (0-diff)». Строки комментария: 220-line edit 1536 tok — 0-diff 1536/1536 (и int8, и seal2 512K); ~100-line function edit 600 tok — 600/600; 20-record JSON update 600 tok — 600/600. Это **4 прогона копирующих фикстур** (по одному на строку; число повторов не указано), в комментарии к PR, не в тесте.
- Non-copy fresh C++20 512 tok **не** 0-diff: «Normal BF16 GEMM tie-break (same as narrow)» — текст-паритет заявляется только для копирующих workloads. Wide там даже медленнее narrow: 476.0 против 483.3 tok/s.
- Главное число: 220-line edit, 1×RTX 4090, Qwen4-35B-A3B UD-IQ4_XS, temp 0.0: wide hybrid 2485.9 tok/s = 10.8× vs plain 231.0; 66.7 tok/rd; 26.8 ms/round (37.3 rounds/s). Узкий hybrid на том же арме 1092.3. Абсолютный гэп к нашему W32 — 2.2–2.4× (`LEVER-SEPPIA.md` §4).

## 3. Strata #8149: Wide-64 — 64, не 128

- PR закрыт (не merged), работа ушла в [#8211](https://github.com/Niko1221/Strata/pull/8211), вышла в v0.2.28 (комментарий Niko1221 2026-12-07). Заголовок: «Solo Wide-64 sm_86 + fused 2-session»; в PR — `CostLearner::kMaxT = DraftPolicy::kMaxT = 64`, `uint64_t real`, `LookupMask` (128-битный) и `--lookup-max-t 64 --lookup-sizes 16,32,48,64`.
- `T` — полная ширина окна: «verify window of this many tokens (the last accepted token and spec-1 drafts)» (`generate.cpp`); в `verify.cpp` из `tokens+1` копируется `T−1` черновиков. Отсюда **T=64 → 1 anchor + ≤63 suffix drafts**, T выбирается из 16/32/48/64. По комментарию Zachary (5090): `T64` срабатывает 13–14×, 20.5 tok/rd, медиана 1098 tok/s (5 прогонов), до 1143.
- **Черновики** — `SuffixDrafter v5` (3-gram + 6-gram, WAYS 8, cursor hint); окно помечено `from_sfx`; MTP-окна идут другими размерами (`--spec`). В арме 1319.0 на 3090 — lookup (edit_py, 2785 tok). Это не общий tree/spec verify.
- **Приёмка.** После `ver.run(T, window, p, ...)` → `outv[0..T−1]` (argmax по строкам): `int a = merged ? T−1 : 0; while (a < T−1 && window[a+1] == outv[a]) ++a; ver.commit(a+1);` — жадный префикс, следующий токен `outv[a]`. Для temp>0 есть отдельный rejection path; 1319.0 — greedy temp 0.
- **Ядро — decode-shaped verify window** (`Verifier::record_window(T)`, CUDA-граф на каждое T), НЕ prefill. Широкие кернелы — те же decode-ядра: `STRATA_Q8_SMEM` BM=16/32 читает веса один раз на T≤64 (GDN q8+qkv 6.42→3.07 мс; out-proj 2.92→1.68), `STRATA_HC_WIDE_DOWN_KS` 3.82→2.08, GDN split=16, `STRATA_QSA_SPLIT_ATTN`, `STRATA_PLE_BATCH`, `STRATA_HEAD_WIDE2` (single-pass wide LM head). Это наш класс механизма, но их ядра и их мера ширины — до 64.
- **Паритет.** PR body: «bit-exact greedy parity» (1×3090, headline 1319.0; `ok=True`). Zachary, 5090: «bit-exact greedy parity 5/5» при 5 прогонах (2763-token prompt, max-new 600), медиана 1098. Это сравнение с greedy-эталоном; в #8454 та же планка описана как «100% bit-exact vs T=1». Число повторов — только 5 в комментарии; на 3090-арме число повторов не указано. **Тестов на 128 нет: максимум — 64.**
- `#8149` про 128 не заявляет; [Strata#8653](https://github.com/Niko1221/Strata/issues/8653) только предлагает «evaluate `STRATA_DF2_ATTN_MODE=causal`, `STRATA_WINDOW_MAX_T=128`, … with DFlash2» — это to-do, не результат.

## 4. Другие 2026-движки: где вообще встречается ≥96

- **vLLM.** Ширина = `num_speculative_tokens`; в доках/примерах 3, 5, 7, 8, 15 (DFlash: block size−1: `num_speculative_tokens: 15` для block 16). В issue [#61738](https://github.com/vllm-project/vllm/issues/61738) «wide speculative decoding verify» назван уже `num_speculative_tokens ≥ 7` — это их порог «wide», не 96. Suffix decoding: `max_tree_depth` 24, дефолт `num_speculative_tokens` 8, «keep ... moderate». DFlash: N=1–11 (AMD-блог 2026-08-23; лучшие N=4–7, у DFlash до N=11).
- **vLLM «128».** В [DSpark adaptive verification](https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification): `num_speculative_tokens: 7`; «a batch of 121 tokens runs the 128-token graph and (mostly) pays for all 128» — 128 это **cudagraph bucket по сумме токенов батча**; «`--max-num-seqs` default 128» — число последовательностей. Это не per-request verify width. Adaptive verification, наоборот, укорачивает verify (`enable_adaptive_verification`).
- **SGLang.** `--speculative-num-draft-tokens` = «Maximum number of draft tokens for verification»; NGRAM default 12 (trie depth 18), DFlash verify block default 16, EAGLE — малые размеры. Единственное ≥96: UNO tree — «V must be at least B and at most 128, and V*K must not exceed 2048»; это **валидационная граница** (пример в доках — 8/32/8, Linear 8/1/8), не замер; статья UNO (arXiv:2609.04010) тренирует block size до 16, а 128 там — LoRA rank.
- **llama.cpp.** `--spec-draft-n-max` default 3; `ngram-mod` default `--spec-ngram-mod-n-max 64`; примеры `ngram-simple`/`map` — `--spec-draft-n-max 64`. Формального 96+ не нашёл; при `draft-dflash` n-max клампится block size модели.
- Итог поиска: ни один движок не показывает рутинный замер per-request verify width ≥96 и тем более 128. Строка «128» рядом с движками — это batch/cudagraph bucket, `max_num_seqs`, верхняя граница UNO, либо (Strata) roadmap.

## 5. Что это значит для нас

| | seppia #75 | Strata #8149 | наша verify (`W64.md`) |
|---|---|---|---|
| ширина | T≤128, m=1+k≤128 | T≤64, m=1+≤63 | m≤45 (измерено), MAXM=64 |
| драфты | SuffixIndex (история+корпус), голосование | SuffixDrafter v5 (3/6-gram) | lookup (1-token ключ), MTP, корпус |
| forward | prefill-путь, одна непрерывная цепочка | decode-verify window, граф на T | decode-шаг, m независимых строк |
| accepts | argmax==draft, chunks ≤8, early exit | `window[a+1]==outv[a]`, `commit(a+1)` | `k_accept_b`: `vtok[r0+a+1]==otok[r0+a]` |
| state | snap-arena checkpoint + replay | commit/rollback штатный | deferred commit |
| паритет | 4/4 copy-edit, 0-diff (1 прогон) | 5/5, bit-exact | 4/4 на 32/33/41/45; 2/4 на 47; 0/4 на 48/49 |

- Различие №1 — **геометрия**: seppia считает 128 строк как один prefill-чанк одной последовательности (вес читается один раз, строки почти бесплатны: ~0.05–0.09 мс/строка против наших 0.424 мс/строка). Наши 45 — про decode-шаг, где m влияет на форму ядер/редукции (near-tie переворот). Это разные измерения, и опыт seppia не говорит, что 46+ «должны быть чистыми» у нас.
- Различие №2 — **источник черновиков**: seppia wide включается только для suffix-совпадения (и только temp≤0); на некопирующем тексте wide хуже узкого (476.0 vs 483.3). Strata 64 — тот же decode-класс, но со своими wide-ядрами и пределом 64.
- **Owner claim не подтверждается**: «width 128 routinely» — нет такого факта у других. Ближайшая реплика seppia — префиксный suffix-верификатор с другим ядром. Чтобы получить наш 128, нужно либо строить prefill-геометрию (см. `docs/PLAN-WIDTH-128.md`, `docs/LEVER-SEPPIA.md` P1), либо отдельно переделывать m-шаг; число 128 из PR #75 не является evidence для второго.
