# REF: Strata — batched/multi-session стек (PR #7815…#9141): что реально применимо на sm_86

Дата: 2026-12-14. Вопрос: что из десяти PR Strata по батчингу, групповой верификации, GDN/QSA-ядрам и
мультисессионному сервингу переносимо в QEngine (`/data/qe-wt/mig230`) для **мульти-агентной** нагрузки
на **2× RTX 3090** с асимметричным PCIe (GPU1 — 4.0 x16, GPU0 — 3.0 x4) и pipeline-параллельным сплитом.

Все ссылки — на `Niko1221/Strata`. Числа Strata — заявления авторов PR (self-reported), если не сказано иное;
проверка «попал ли код в `main`» сделана отдельно по дереву `main` на 2026-12-14 и помечена **проверено в main**.
Наш собственный стенд и код цитируются как `путь:строка` в `/data/qe-wt/mig230` (это не веб-источник).

## 0. Метод провенанса (чтобы числам можно было доверять)

- Метаданные: `https://api.github.com/repos/Niko1221/Strata/pulls/<n>` (state, `merged`, `merged_at`, additions, commits).
  Диффы: `https://patch-diff.githubusercontent.com/raw/Niko1221/Strata/pull/<n>.diff` — скачаны в `/tmp/prs/`,
  грep по ним ниже. Комментарии: `/issues/<n>/comments`; ревью-комментариев по строкам нет ни в одном PR
  (`/pulls/<n>/comments` = `[]` у всех десяти), то есть вся дискуссия — в трекере.
- **Ни один из десяти PR не смержен** (`merged: false`, `merged_at: null` у всех). Это не значит «отклонён»:
  у проекта политика «один консолидирующий PR + squash-релиз», и половина закрытий — housekeeping
  или superseded. Поэтому ниже у каждого PR стоит `merged_at` и слова мейнтейнера.
- Проверка факта поставки (#8211) шла по коду в `main`, а не по словам: см. §1.
- Ревью-замечаний от мейнтейнера к ядрам нет вообще; единственный содержательный технический аудит —
  от другого контрибьютора (@zacharyblasczyk) в #8149.

## 1. Состояние: кто куда уехал, и что из этого реально в релизе

| PR | state | merged_at | закрыт | судьба по словам мейнтейнера |
| --- | --- | --- | --- | --- |
| #7815 | closed | null | 2026-12-07 | «part of the combined PR #8211, which shipped in Strata engine 0.1.76» |
| #7823 | closed | null | 2026-12-07 | то же |
| #7850 | closed | null | 2026-12-07 | то же |
| #7857 | closed | null | 2026-12-07 | то же |
| #7861 | closed | null | 2026-12-07 | то же |
| #7879 | closed | null | 2026-12-07 | то же |
| #8149 | closed | null | 2026-12-07 | то же (коммиты вошли в #8211 с сохранением авторства) |
| #8737 | closed | null | 2026-12-09 | сначала «housekeeping … not a rejection», потом закрыт автором как superseded консолидированным **#8860** |
| #8860 (контекст) | closed | null | 2026-12-10 | сам #8860 закрыт; его содержимое вошло в **#9141** |
| #9141 | **open** | null | — | преемник: «Flipped #9141 Ready and closed all 10 superseded Draft PRs pointing here» |
| #8211 | closed | null | 2026-12-07 | «Shipped in Strata engine 0.1.76» — **поставлен opt-in'ом**, см. ниже |

Ссылки на состояния: [#7815](https://github.com/Niko1221/Strata/pull/7815), [#7823](https://github.com/Niko1221/Strata/pull/7823),
[#7850](https://github.com/Niko1221/Strata/pull/7850), [#7857](https://github.com/Niko1221/Strata/pull/7857),
[#7861](https://github.com/Niko1221/Strata/pull/7861), [#7879](https://github.com/Niko1221/Strata/pull/7879),
[#8149](https://github.com/Niko1221/Strata/pull/8149), [#8737](https://github.com/Niko1221/Strata/pull/8737),
[#9141](https://github.com/Niko1221/Strata/pull/9141), [#8211](https://github.com/Niko1221/Strata/pull/8211),
[#8860](https://github.com/Niko1221/Strata/pull/8860).

### 1.1 #8211 действительно поставлен? Да — но только как opt-in

Комментарий мейнтейнера (id `7493573959`, 2026-12-07T19:26:30Z):

> «Shipped in Strata engine 0.1.76, with every author kept in the history. … The NVIDIA speed parts are opt-in
> for now (`STRATA_NV8211=1`); the fixes are on for everyone. Deferred items continue in #8454.»
> — https://github.com/Niko1221/Strata/pull/8211#issuecomment-7493573959

Релизные заметки 0.2.28 подтверждают и объясняют, почему opt-in:

> «**Community NVIDIA speed work (PR #8211), opt-in.** `STRATA_NV8211=1`. About 13% faster decode on an RTX PRO 6000.
> It stays off by default until its answers are shown identical to 0.1.75.1. Its correctness fixes are on for everyone.»
> — https://github.com/Niko1221/Strata/releases/tag/v0.2.28

Код в `main` (проверено): гейт `engine/include/strata/core/nv8211.hpp` с шапкой «which NVIDIA cards take the speed
parts of the community NVIDIA work (PR #8211, merged for 0.1.76)… with every switch unset, EVERY card gets the
released 0.1.75.1 behaviour» и с честной причиной: «The gate on an RTX PRO 6000 (UD-Q4, `--kv int8`) measured them
at +13 % decode, but the owner branch's greedy ids left the released ones at token 302 of 400»
([nv8211.hpp#L1-L12](https://github.com/Niko1221/Strata/blob/main/engine/include/strata/core/nv8211.hpp#L1-L12)).
То есть: **числа есть, побитового равенства с предыдущим релизом нет** — и это записано в коде, а не только в PR.

Батчевые части поставлены тоже (`main` на 2026-12-14):

| Что | Где в `main` |
| --- | --- |
| `GdnConvGroups` + `static_assert(sizeof(GdnConvGroups) <= 2048, "sm_86 4KB kernel param limit")` | [verify_kernels.hpp#L40-L47](https://github.com/Niko1221/Strata/blob/main/engine/include/strata/kernels/verify_kernels.hpp#L40-L47) |
| `kGdnDeferredR = 8`, `GdnDeferredHead { float g[8]; float k[8][128]; float delta[8][128]; }` | [verify_kernels.hpp#L84-L90](https://github.com/Niko1221/Strata/blob/main/engine/include/strata/kernels/verify_kernels.hpp#L84-L90) |
| `gdn_conv_l2_groups_kernel` (:85), `gdn_deferred_kernel` (:488), `gdn_deferred_flush_kernel` (:577), `gdn_conv_l2_groups` (:1721) | [verify_kernels.cu](https://github.com/Niko1221/Strata/blob/main/engine/src/kernels/cuda/verify_kernels.cu) |
| `block_scores_slot_groups_rows_kernel` / `_multi_kernel` (:2208/:2222), `qsa_block_scores_slot_groups` (:3088), capped launch (:3110) | [qsa_select.cu](https://github.com/Niko1221/Strata/blob/main/engine/src/kernels/cuda/qsa_select.cu) |
| `STRATA_BATCH_FIXED_GRAPH` парсится и применяется (:18442, :18863, :19812) | [generate.cpp](https://github.com/Niko1221/Strata/blob/main/engine/src/program/generate.cpp) |
| Дефолтный параллельный стек для Linux CUDA при ≥2 слотах: `STRATA_BATCH_GDN_GROUPS`, `STRATA_BATCH_ATTN_ROWS`, `STRATA_BATCH_SELF_COMMIT`, `STRATA_QSA_SLOTS`, `STRATA_SLOT_*`, `STRATA_CKPT_POOL*` | [arch_defaults.cpp#L236-L248](https://github.com/Niko1221/Strata/blob/main/engine/src/core/arch_defaults.cpp#L236-L248) |

Тонкость, которая меняет чтение таблицы «opt-in/off»: **групповая GDN-конволюция (#7823) в поставленном движке
включена по умолчанию** — не через `STRATA_NV8211`, а через `parallel_stack_table()`: «on with 2 or more batch slots
on Linux CUDA» ([settings-register.json](https://github.com/Niko1221/Strata/blob/main/terminal/data/settings-register.json),
запись `STRATA_BATCH_GDN_GROUPS`). А `STRATA_BATCH_FIXED_GRAPH` и `STRATA_GDN_DEFERRED` — отдельные opt-in флаги,
к `nv8211.hpp` не привязаны.

## 2. По PR

### #8149 — SM86 multi-session не существует: есть Solo Wide-64 и «fused 2-session»

Консолидация пяти sm_86-волн (@RubenTorney): Solo Wide-64 (T≤64) с калибровкой `kShape[9..64]` на SM86, суффиксный
драфтер v5, coalesced SMEM `Q8_0` TC, адаптивный `STRATA_GDN_SPLIT`, `kMaxBatch=256` prefill, DFlash2 «solo defer»,
и — единственное, что относится к мультисессии — «fused 2-session batch». 29 файлов, +4 232/−1 508, 10 коммитов,
`state: closed`, `merged_at: null` (https://github.com/Niko1221/Strata/pull/8149).

Числа (1× RTX 3090 24 GB @280 W, Qwen4-35B-A3B `IQ4_XS` + DFlash2-Q4, `--kv int8`, greedy, bit-exact заявлено):
edit-декод **1 319.0 tok/s** (32K), 1 040.9 @64K, 932.6 @128K, 798.4 @256K («4.38× vs upstream» 182.3);
fresh-декод 310–379; prefill 5 703.1 @32K → 4 698.0 @256K; **(«--batch 2, one 3090») 1 150.6 tok/s aggregate
(605.2 + 575.3 per session), «3.59× vs 320.2 tok/s single-session baseline»**
(https://github.com/Niko1221/Strata/pull/8149).

Про «3.59×»: база 320.2 — это *fresh decode* (в той же таблице 310.5/321.5/316.6…), а 1 150.6 — fused-2-session
прогон на 4 800 токенов (суффиксный/edit-подобный режим). Сравнение с собственной одиночной edit-скоростью даёт
агрегат **0.87×** от 1 319.0 и **0.46×** на сессию — то есть это почти линейное масштабирование *по пропускной способности
карты* при почти двукратной потере скорости каждой сессии, а не трёхкратный выигрыш. Цифра «3.59×» — маркетинговая
агрегация двух разных нагрузок.

Аудит (единственный технический в этих PR): @zacharyblasczyk нашёл 3 поломки сборки, 9 нарушений spill-бюджета на
`sm_120` и 4 бага корректности — чтение `scr.down_part` без проверки выравнивания, `qNaN → -0.0` в bf16-конверсии +
недетерминированный `atomicAdd` в роутере, `atoi` vs `s[0]=='1'` в `STRATA_GDN_SPLIT`, незакрытый flush в
`STRATA_SOLO_DF2_DEFER` при отмене клиента (https://github.com/Niko1221/Strata/pull/8149#issuecomment-7440116446).
Вывод: **брать идеи и цифры, не патч**.

### #7815 — группировка верификации шире 8 строк (T=16)

Поднимает захардкоженные `GdnGroups`/`kAttnRowsMax`/`kScoreMaxGroups`/`kKvResolveMaxGroups` с 8 до `kWindowMaxT` и
добавляет `STRATA_BATCH_MTP_WIDE` для широких batch-MTP окон; ключевая часть — арифметика бюджета параметров ядра:
«`static_assert` verified well under `sm_86`'s 4 KB parameter limit: `GdnGroups` 392 B, `QsaAttnPoolsRows` 1160 B,
`QsaScoreGroups` 392 B, `KvResolveMapGroups` 1288 B, `KvCopyGroups` 1800 B at `T=16`» (https://github.com/Niko1221/Strata/pull/7815).
128 добавлений, 12 файлов, 1 коммит, `merged_at: null`.

Числа — только `sm_120`: 1×5090 `--batch 16` **1 106.0 tok/s** (13.09 ms/окно, 15.82 строки), 5090+5080
`--batch 32 --batch-groups 2` **1 558.8 e2e / 1 675.2 steady**, MTP-wide на 5090 826.8. По `sm_86` — только
компиляция и размеры структур. В `main` идея живёт (verify-структуры с массивами `kVerifyMaxT`), но выигрыш
проявляется лишь в сборке `-DSTRATA_WINDOW_MAX_T=16`, а дефолт — 8.

### #7823 — slot-grouped GDN conv1d (и это единственное, что уехало в дефолт)

Было: `record_window` в цикле по слотам запускал `gdn_conv_l2_multi` — «16 launches/layer × 30 GDN layers = 480 launches
per `T=16` step», 0.56 ms против 0.07 ms в одиночной верификации. Стало: `GdnConvGroups` (264 B при T=16) +
`gdn_conv_l2_groups` с `grid.y = group`, `grid.z = token`, та же арифметика `gdn_conv_l2_body`; откат —
`STRATA_BATCH_GDN_GROUPS=0` (https://github.com/Niko1221/Strata/pull/7823). +114 строк, 4 файла.

Числа: 1×5090 `--batch 16`, GDN `conv` **0.56 → 0.09 ms (6.2×)**, bitwise-паритет на 30 кейсах `batch_rows_parity`
(в т.ч. 16-слотовые группы, mixed-length, `commit=0/1`). По `sm_86` — только `ptxas`: 32 регистра, 0 spills.
**В `main` включено по умолчанию** для Linux CUDA при ≥2 слотах (§1) — это самый «поставленный» из шести.

### #7850 — прямая индексация групп в QSA block scoring + cap сетки

Убирает развёрнутую цепочку `for (i = 1; i < kScoreMaxGroups; ++i) if (g == i)` в двух ядрах `qsa_select.cu` и
заменяет её на `groups.pooled[g]`/`groups.first[g]`/`groups.ntok[g]` по `g = blockIdx.y`; плюс `grid.x`
ужимается до `min(256, ceil(max_blocks / SCORE_WARPS))` вместо безусловных 256 (на 2K контексте — 75 % простаивающих
CTA, 16 384 CTA на слой при `T=64`). Итого **+10/−27 строк в одном файле**
(https://github.com/Niko1221/Strata/pull/7850).

Числа: 1×5090, 2K ctx batch — `scores+topk` при `T=64` **1.37 → 0.37 ms (3.70×)**, весь `T=32` прогон 15.42 → 15.05 ms.
По `sm_86`: «`qsa_append_groups_parity` passed 100% bitwise … and RTX 3090 (`sm_86`) on the development branch» —
то есть паритет, без перф-чисел. В `main` — без флага (проверено: `groups.pooled[g]` в ядрах).

### #7857 — fixed-layout batch graphs: 1 граф на прогон вместо 189 захватов

Причина: кэш CUDA-графов в `Verifier::stage_batch` ключуется точным списком активных слотов `bkey(rows, S, hbase)`,
поэтому каждый промежуточный набор слотов (ramp-up, замена слота) порождает новый захват — «189 captures during a
192-request `CONC=64` run, costing ~1.5 ms/window». Решение: `STRATA_BATCH_FIXED_GRAPH=N` (opt-in, требует
`STRATA_BATCH_SELF_COMMIT`) — неактивные слоты добиваются фиктивными строками `(token=0, pos=0)`, активный список
фиксируется как `0..batch-1`, выходы-пустышки отбрасываются, host-состояние `ple_prev` неактивных строк
восстанавливается, сэмплеры пустых слотов переводятся в greedy. 189 добавлений, 2 файла
(https://github.com/Niko1221/Strata/pull/7857).

Числа: 1×5090 `--batch 64`, 2K ctx, N=192 — захватов **189 → 1**, `run` 27.38 → **25.80 ms/окно (−1.58)**, `CONC_64` e2e
1 516.0 → **1 678.6 tok/s (+10.7 %)**, sustained 1 911.8 → 2 010.6 (+5.2 %), steady 2 087.4 (+9.0 %). Продолжение:
с `STRATA_BATCH_CONCURRENT_READ=1` захватов **146 → 1** (2 262.7 steady), на 2-GPU pipelined (5090+5080, `--batch 128`)
**256 → 4** (2 920.5 steady) (https://github.com/Niko1221/Strata/pull/7857#issuecomment-7416339652).
**По `sm_86` чисел нет.**

### #7861 — отложенная запись GDN-состояния (R=8) — единственный батчевый PR с числами на 3090

`STRATA_GDN_DEFERRED=1`: вместо перезаписи всей матрицы состояния (2 MiB FP32 на слот на слой за шаг) копятся
до 8 FP32 rank-1 обновлений в компактных записях `GdnDeferredHead` (`g[8]`, `k[8][128]`, `delta[8][128]`) и
материализуются обратно в `gdn_state` каждый 8-й шаг внутри графа; сброс — на каждой неотложенной границе:
одиночная верификация, batch-commit, replay сессии, checkpoint save/snapshot/park/copy, вход в prefill;
`session_zero`/restore — обнуление. Metal явно не поддержан («deferred GDN is not supported on Metal»).
9 файлов, +521/−3 (https://github.com/Niko1221/Strata/pull/7861).

Числа (Qwen4-35B-A3B NVFP4, 30 GDN-слоёв):

- `gdn_parity --bench-deferred`, 30 слоёв × 64 слота: **RTX 3090 (`sm_86`): 9.8264 → 7.7828 ms/step (−2.04 ms, 1.26×)**;
  RTX 5090: 5.3478 → 3.4697 (−1.88 ms, 1.54×); паритет `max output rel-rms = 2.19e-7`, `state rel-rms = 1.53e-7`.
- e2e 1×5090 `--batch 64`: окно 25.30 → 23.68 ms, sustained 2 122.2 → **2 244.2 tok/s (+5.8 %)**; 2-GPU pipelined
  2 743.1 → 2 920.5 (+6.5 %); 3-GPU DP2 3 283.7 → 3 432.9 (+4.5 %).
- **Главная оговорка в самом PR**: «64-slot greedy generation check (64 × 160 tokens, >20 `R=8` flush cycles/slot):
  0/64 empty/degraded, **20/64 exact string match**, 64.8 % mean common prefix». То есть на длинном прогоне
  совпадает с точным путём лишь треть слотов — rel-rms 2e-7 на шаг накапливается в дрейф токенов.

### #7879 — 64-слотное QSA decode attention одним запуском

`STRATA_QSA_ATTN_BATCH64=1` (opt-in): компактный per-slot дескриптор (2 560 B) позволяет прогнать все 64 слота
парой launch'ей chunk+merge на слой вместо 8-слотовых чанков; включается только при `use64 = batch64 && !fp8 && n_q > 8`,
FP8-пулы остаются на 8-слотовом пути. 5 файлов, +229/−33 (https://github.com/Niko1221/Strata/pull/7879).

Числа (микробенч `qsa_slots_parity`, `q4_lite T=64`, bit-exact): 5090 64 слота 0.1516 → **0.0353 ms (4.29×)**;
**RTX 3090 0.7988 → 0.1581 ms (5.05×)**. Живой прогон: 10 слоёв QSA на 5090 `--batch 64` 0.55 → 0.31 ms.
И поучительный A/B на sm_86 от @CyberZenSec: при `--parallel 1 --spec 4` флаг **регрессировал** 15K/61K декод
(−5.0 %/−11.0 %), а @Noir-Lime объяснил, что при `n_q ≤ 4` компактное ядро вообще не запускается — «both arms
execute the same baseline kernel, meaning the differences in that table reflect run-to-run variance»
(https://github.com/Niko1221/Strata/pull/7879#issuecomment-7422982305, ответ — #issuecomment-7423003832).

### #8737 — MTP-драфтинг: 2-tier vocab, dual stream, conditional graph

Opt-in'ы поверх MTP: `STRATA_MTP_2TIER_VOCAB=1` (переключение 40.5K/106K головы драфтера с гистерезисом, 0 MiB VRAM),
`STRATA_MTP_DUAL_STREAM=1` (перекрытие fc_emb||fc_hid, K/V+append||Q+norm_rope), `STRATA_MTP_COND_GRAPH=1`
(CUDA Conditional Graph, `cudaGraphCondTypeIf`), `STRATA_MTP_FAST_PROB_SAMPLE=1` (стохастический сэмплер драфта),
`STRATA_MTP_CONF_TAU`/`STOCH_TAU` (адаптивный early-stop). 26 файлов, +3 438/−190, 7 коммитов, `merged_at: null`;
закрыт автором как superseded **#8860** («includes all commits from `#8737` verbatim»)
(https://github.com/Niko1221/Strata/pull/8737#issuecomment-7536214394). В релиз не попал: сканирование 0.1.77
показывает, что `STRATA_MTP_2TIER_VOCAB`, `STRATA_MTP_DUAL_STREAM`, `STRATA_MTP_COND_GRAPH` «are all absent»
(https://github.com/Niko1221/Strata/pull/8737#issuecomment-7525232502).

Числа на 5090 — проценты; для нас важнее два независимых sm_86-замера:

- **1× RTX 3090, `UD-IQ4_XS`, `--spec 3`, CUDA 12.0**: unset-паритет с 0.2.29 (290.1 vs 290.9 greedy; 8/8 и 8/8 exact);
  `2TIER_VOCAB` **+1.3 % greedy / +3.7 % при T=1.0** (8/8 exact); `DUAL_STREAM` — «zero overhead on single card»
  (315.9 vs 315.5, одинаковый TTFT); комбо `T>0` fast sampler + 2TIER + DUAL **+8.1 %** (304.4 vs 281.7)
  (https://github.com/Niko1221/Strata/pull/8737#issuecomment-7520103849).
- **3-карточный PCIe `--layer-split` (2× RTX 4080 + RTX 3090, PHB, без NVLink)**: `2TIER_VOCAB` +3.6…+6.5 %;
  поставляемый словарь `draft_vocab_cyrillic.bin` дал **203.4–204.0 tok/s (+12 %)** при падении acceptance 71 % → 53 %;
  а `DUAL_STREAM`, `COND_GRAPH`, `FAST_PROB_SAMPLE` на 3-карточном сплите дали **−13…−19 % декода и ~2× TTFT**
  из-за кросс-PCIe синхронизаций потоков; автор это подтвердил и задокументировал в `settings-register.json`
  (https://github.com/Niko1221/Strata/pull/8737#issuecomment-7519825894, подтверждение — #issuecomment-7534242251).

### #9141 — преемник всего стека (open): тянет батч-сервинг, память и KV под мультиагентов

Открытый консолидирующий PR: 169 файлов, +29 427/−2 774, 73 коммита (с мержами), база `7db50583b`, голова `a498c31e6`;
внутри — #8860 (а через него #8737), #9128 (порча данных `dense_i8_tc_mmvq` в T=8), #9067 (illegal access 2-GPU
DFlash2 layer-split), #9073, #9072, плюс: elastic VMM slots, cache borrowing, slim slots, **shared KV pool**, prefix CoW,
`STRATA_DF2_BATCH_AUTO`, busy-aware prefill cap + **CUDA Green Contexts**, `STRATA_NATIVE_DENSE_ARENA`,
idle-eviction/borrower protection, и фикс `QsaScoreRows` 9..16 («chunks `qsa_block_scores_rows` by 8 … 0-ULP identical»)
(https://github.com/Niko1221/Strata/pull/9141).

Числа на sm_86 (важнейшее для нас — единственная 2×3090-строка с батчем во всём наборе):

- **2× RTX 3090, `--layer-split 20`, production-трафик**: 10 377 запросов, 524K контекст, p50 158K / p90 334K промпта,
  94 % cache reuse → **190.9 p50 / 238.3 p90 dec tok/s**, TTFT **0.8 s p50 / 2.2 s p90**. Арма `main` нет, промпты —
  «whatever clients sent» (https://github.com/Niko1221/Strata/pull/9141#issuecomment-7642374060).
- **1× RTX 3090, Windows, ABBA `8f9a4a315` vs `main`**: **+19.6 % decode** (253.6 → 303.4 tok/s), +5.5 % edit,
  +9.6 % 32K cold prompt, тот же VRAM (https://github.com/Niko1221/Strata/pull/9141#issuecomment-7642829269).
- 1× RTX 3090, `4×262K` на Q4/Q5/Q6/Q8_0: **+112 %…+227 %**, `8/8` на `8×32K` (https://github.com/Niko1221/Strata/pull/9141#issuecomment-7579869495).
- 1× RTX 5090, batch-скейлинг (`STRATA_DF2_BATCH_AUTO` + Tier-1): `UD-IQ4_XS` B=32 декод 618.3 → **2 308.9 tok/s (3.73×)**,
  агрегат 496.6 → 1 203.7; смешанный сервинг (3 активных декод-слота + 16K промпт): максимальный стоп декода
  **168.5 → 73.9 ms (−56 %)**, TTFT −26 %, агрегат **+18 %** (https://github.com/Niko1221/Strata/pull/9141).

### #8211 — консолидация 106 коммитов и 163 файлов: поставлен, но не как дефолт

+32 269/−4 838, 106 линейных коммитов, `merged_at: null`, закрыт в тот же час, что и шесть Noir-Lime PR,
с комментарием «Shipped in Strata engine 0.1.76» (§1.1). Внутри — вся батчевая шестёрка (#7815/#7823/#7850/#7857/#7861/#7879
коммитами `66e473f13`/`7db1b69ab`/`6f00e965d`/`15de50b92`+`c29a60bb0`/`d2431471a`/`0fb045533`), sm_86-дефолты
(`2e8ca47d6`), Wide-64 и DFlash2, плюс community-фиксы (https://github.com/Niko1221/Strata/pull/8211).

Числа: 1×5090 `UD-Q4_K_XL`, `--serve --batch`: B=24 **1 612.0 tok/s** (3.01× над `main`), B=32 дефолт 2 051.5 →
**2 226.1 (+8.5 %)** полным opt-in-бандлом (100 % идентичный вывод по слотам); 1×3090 — только в PR-треде:
Wide-64 edit **1 101.4 / 980.7 tok/s** («2.38×», 21/21 bit-exact), `c=4` **180.4 tok/s**
(https://github.com/Niko1221/Strata/pull/8211#issuecomment-7465148671), 2×3090 Windows +24 % (344.8) / +31 % (354.3)
(#issuecomment-7469685171), RTX 3060 Wide-64 +7.7 % (#issuecomment-7470498538).

**Самый важный для нас факт из #8211 — дефект, а не цифра**: @Noir-Lime, 1× RTX 3090, сборка
`-DSTRATA_WINDOW_MAX_T=64`, `--batch 32`: «**exits** (`qsa_block_scores_rows: unsupported geometry`) as soon as a
batch window reaches 9 slots. It is reproducible every time»; причина — `rows_ok` пускает до `kAttnRowsMax=16`, а
`MQ=8`; «`parallel_stack_table()` turns on `STRATA_BATCH_ATTN_ROWS=1` for every arch»; обход —
`STRATA_BATCH_QSA_STREAM_OPT=1` (https://github.com/Niko1221/Strata/pull/8211#issuecomment-7467232247). С этим обходом
3090 b32 = 770/786 tok/s против 864/881 у их форка; 5090 b64 1 573/1 594 → 2 342/2 429.
**Этот же дефект чинит #9141** коммитом `affc7f6d0` (chunking `qsa_block_scores_rows` по 8).

## 3. Сводная таблица

| PR | state (merged_at) | area | SM86 relevance | measured numbers / hardware | portability to QEngine | take / skip |
| --- | --- | --- | --- | --- | --- | --- |
| [#7815](https://github.com/Niko1221/Strata/pull/7815) | closed (null) | широкая групповая верификация T=16, бюджет параметров ядра | medium: только компиляция и 4 KB static_assert | 5090 b16 1 106.0 tok/s; 5090+5080 b32 1 558.8 e2e; SM86 — нет | low | взять арифметику 4 KB-бюджета как правило; код не нужен |
| [#7823](https://github.com/Niko1221/Strata/pull/7823) | closed (null) | slot-grouped GDN conv1d | medium: 32 рег., 0 spills; паритет на 5090 | 5090 b16 conv 0.56→0.09 ms (6.2×), 480→1 launch/шаг | none (у нас уже `grid.y = nsg`) | взять чек-лист bitwise-паритета mixed-length/commit; код — нет |
| [#7850](https://github.com/Niko1221/Strata/pull/7850) | closed (null) | QSA block scoring: прямая индексация + cap сетки | medium: паритет на 3090 (dev-ветка) | 5090 T=64: 1.37→0.37 ms (3.70×) | none | взять правило «grid.x = работа/варпы»; код — нет |
| [#7857](https://github.com/Niko1221/Strata/pull/7857) | closed (null) | fixed-layout batch CUDA graphs | low-medium: чисел на 3090 нет; churn виден на 5090/5080 | 5090 b64: 189→1 захват, 25.80 ms/окно, +10.7 % e2e; 2-GPU 256→4 | low (наш ключ графа — форма, не список слотов) | взять контракт «добить до фиксированной формы + восстановить host-состояние» |
| [#7861](https://github.com/Niko1221/Strata/pull/7861) | closed (null) | отложенная запись GDN-состояния R=8 | **high: единственный батчевый замер на 3090** | 3090 9.8264→7.7828 ms/step (1.26×); 5090 1.54×; e2e +5.8 %; 20/64 exact strings | medium (нужен flush-дисциплина) | взять идею и список 8 границ сброса; включать только opt-in |
| [#7879](https://github.com/Niko1221/Strata/pull/7879) | closed (null) | 64-слотный QSA decode attn | **high (микробенч)**: 5.05× на 3090 at 64 slots | 3090 0.7988→0.1581 ms; 5090 4.29×; при n_q≤8 — no-op | none/none (у нас один launch на m строк) | взять дисциплину гейта «мерить там, где ядро реально запускается» |
| [#8149](https://github.com/Niko1221/Strata/pull/8149) | closed (null) | Solo Wide-64 sm_86 + fused 2-session | **high: самый большой датасет 3090** | 3090 edit 1 319.0; 798.4 @256K; batch-2 агрегат 1 150.6 | medium (идеи), low (патч) | взять адаптивный GDN split, defer-драфтер, методику 2 сессий; патч — нет |
| [#8737](https://github.com/Niko1221/Strata/pull/8737) | closed (null) | MTP: 2-tier vocab, dual stream, cond graph | high (есть 3090-замеры) | 3090: 2TIER +1.3/+3.7 %, DUAL 0 %, комбо +8.1 %; 3-card PHB: DUAL/COND −13…19 % | medium (только 2-tier vocab) | взять 2TIER + приём «мерить на своём сплите»; DUAL/COND — нет |
| [#9141](https://github.com/Niko1221/Strata/pull/9141) | **open** (null) | преемник: батч-сервинг, KV/память, prefix CoW, ITL-cap prefill | **high: есть 2×3090 production-строка и 3090 ABBA** | 2×3090: 190.9/238.3 tok/s, TTFT 0.8/2.2 s; 3090 +19.6 % decode; 5090 B=32 3.73×, стоп декода −56 % | high (CoW/slots/ITL), low (Green Contexts) | взять бюджет ITL и prefix CoW/shared KV; Green Contexts — нет |
| [#8211](https://github.com/Niko1221/Strata/pull/8211) | closed (null), **но поставлен** | консолидация 106 коммитов, батч + sm_86 + Wide-64 | high (но sm_86-числа — в треде, не в релизе) | 5090 B=32 2 051.5→2 226.1; 3090 b32 по умолчанию **падает**; 770 с обходом | medium: только как источник ядер и гейтов | взять групповые ядра и nv8211-гейт как образец «opt-in + записанная причина»; включать дефолтом — нет |

Каждая строка таблицы — ссылка на PR; привязка чисел к железу и цитаты расписаны в §2 со ссылками на конкретные комментарии.

## 4. Что брать первым

Порядок — по ожидаемому приросту *goodput* на 2×3090 с асимметричным PCIe при M агентах, а не по красоте
патча. Опорные факты нашего стенда: шаг на `c=1` = **5.57 ms фиксированной цены** (запуск графа двух стадий +
граница PP + host-бухгалтерия) + 1.27 ms на MTP-черновик + 0.56 ms на каждую дополнительную lookup-строку;
перелом окупаемости строки — 17 строк холодной фикстуры и 33 тёплой; прод 627.9 tok/s `c4` / 892.8 `c8`
(`docs/SM86-PROFILE.md`, §«Коротко»); GPU0 сидит на PCIe 3.0 x4, и лишний раунд через границу PP стоит денег
(`docs/MASTER.md`, §1 — топология карт).

1. **Бюджет ITL на prefill + prefix CoW/shared KV (#9141).** Единственный пункт, который бьёт не по стоимости
   строки, а по *остановкам*: у нас prefill на обеих стадиях замораживает все места, а в PP это ещё и граница.
   У них измерено «max decode freeze 168.5 → 73.9 ms (−56 %), 16K TTFT −26 %, агрегат +18 %» на 5090
   (https://github.com/Niko1221/Strata/pull/9141) — и это ровно наш профиль боли при M=5. Prefix CoW/shared KV
   добавляют к этому повторное использование общего системного промпта: у них 94 % cache reuse в 2×3090-проде
   (https://github.com/Niko1221/Strata/pull/9141#issuecomment-7642374060). Ожидаемый эффект: рост агрегата на
   смешанной нагрузке (агент думает → следует tool-call → снова prefill) при том же железе.
2. **Отложенная запись GDN-состояния (#7861), но только как opt-in с нашим собственным паритет-гейтом.** Это
   единственное ядро в наборе, у которого есть честный замер на 3090: −2.04 ms/step, 1.26× (30 слоёв × 64 слота).
   У нас состояние пишется каждый шаг на каждый сегмент (`k_dn_rec_bq`/`k_dn_rec_b` в `src/flash/flash_batch.cuh:559/562`,
   конволюция — `:553` с `grid.y = nsg`),
   и трафик растёт с числом мест; при 5 местах это прямой кандидат. Риск зафиксирован в их же данных: 20/64
   exact strings на длинном прогоне — значит, гейт «0-ULP на нашем корпусе» обязателен, и flush нужен на каждой
   границе PP-стадии и каждом hand-off слота.
3. **2-tier draft vocab (#8737).** Самый дешёвый по цене внедрения: 0 MiB VRAM, только чтение головы драфтера
   (у них head gemv 110 → 44 µs, −60 %), на 3090 +1.3…3.7 % при точном паритете, на 3-карточном PHB-сплите
   +12 % со словарём-подмножеством (https://github.com/Niko1221/Strata/pull/8737#issuecomment-7520103849,
   #issuecomment-7519825894). У нас MTP-голова читается на последней стадии — той же, через которую идёт граница PP;
   поэтому -60 % на голове стоит брать, но acceptance надо перемерить на нашем миксе (у них он падал 71 % → 53 %).

Если бы можно было взять четвёртое — **#7857 как контракт, а не код**: «добить окно до фиксированной формы,
сохранить host-состояние пустых строк, сэмплеры пустышек — в greedy». У нас ключ графа уже бесслотовый
(`src/flash/flash_batch.cuh:934`: `key = lpb_<<43 | bmask_<<42 | con_<<40 | ragged<<24 | nseg<<16 | k<<1 | bsamp_`),
то есть churn'а в 189 захватов нет, но ключ зависит от `nseg` и `ragged` — при переменном числе мест это до 5 форм
на стадию, и это стоит один раз измерить, а не предполагать.

## 5. Что несовместимо

- **Blackwell-only**: MXFP8 MoE prefill (`STRATA_PF_MXFP8_MOE`, `STRATA_PF_MXFP8_N512`, `*_IQD`, `*_HCDOWN`),
  512-wide NVFP4 sub-warp decode, `sm_120` tiles/SH9/`sm120_series`-гейты, отдельная библиотека `strata_pf_fp4` для
  `sm_120a`/`121a`, `STRATA_DF2_SM120_GEMM`. Показательно, что даже на 5090 MXFP8-MoE на `UD-Q4_K_XL` даёт
  «`0.94×–0.99×`» — то есть это не «ускорение, которого у нас нет», а SKU-специфика
  (https://github.com/Niko1221/Strata/pull/8211).
- **FP4/FP8-пути**: NVFP4-ядра, FP8-KV дескрипторы (в #7879 64-слотный путь для FP8 «safely falls back to the existing
  8-slot path» — https://github.com/Niko1221/Strata/pull/7879), Ozaki `3×FP16` скоррер `STRATA_SELECT_F16=3`
  (в `nv8211.hpp` вынесен отдельно как «rounds differently»).
- **Green Contexts (#9141)**: в их же заголовке область — «Minimum SM partition alignment for Blackwell (sm_120) and
  Hopper/Ada Green Contexts», плюс требование CUDA ≥ 12.4 и драйвера с `minSmPartitionSize`
  (https://github.com/Niko1221/Strata/pull/9141, файл `engine/include/strata/core/green_ctx.hpp`). Для Ampere/sm_86
  ни строки, ни теста — на 2×3090 планировать нельзя.
- **Conditional graph / dual stream на Multi-GPU**: `STRATA_MTP_COND_GRAPH` требует CUDA 12.4+ («compiles out
  below CUDA 12.4» — приёмка #8737 на 3090 с CUDA 12.0), а на 3-карточном PHB-сплите оба флага дали −13…19 %
  декода. Наш сплит — ровно PHB без NVLink.
- **Metal/HIP/SYCL-ветки** (в т.ч. «deferred GDN is not supported on Metal») и **sm_121/DGX Spark** — мимо.
- **Не портировать целиком**: #8149 (4 бага корректности, 9 spill-нарушений —
  https://github.com/Niko1221/Strata/pull/8149#issuecomment-7440116446) и «дефолтные» батчевые бандлы #8211
  (на 3090 они приводили к падению на 9+ строках, https://github.com/Niko1221/Strata/pull/8211#issuecomment-7467232247).

## 6. Чего в этих PR нет

- **Нет ни одного A/B мультисессии на 2×3090.** Все 2×3090-строки — это (а) Windows layer-split в *single-stream*
  (+24 % code, https://github.com/Niko1221/Strata/pull/8211#issuecomment-7469685171) и (б) production-прогон #9141
  без арма `main` и с p50-промптом 158K (https://github.com/Niko1221/Strata/pull/9141#issuecomment-7642374060).
  Ни одной цифры «2×3090, ≥2 одновременных места, известный контекст» в наборе нет.
- **Нет батчевых чисел на 3090 при реалистичном контексте.** Единственный 3090 b32 (770/786 tok/s) — NVFP4,
  `--max-context 1024`, 512 токенов на запрос: короткоконтекстный микробенч, который ничего не говорит о местах
  с 158K промпта (https://github.com/Niko1221/Strata/pull/8211#issuecomment-7467232247).
- **Нет анализа expert-union и попаданий ExpertCache при M сессиях.** Как растёт объединение активных экспертов
  с числом мест, как падает hit-rate, сколько VRAM на место — ни в одном PR. Ближайшее: cap «`--expert-cache auto`
  at `n_layers * n_experts` when no `--expert-profile` is loaded (−6.80 GiB on 100 %-resident NVFP4)» в #9141 —
  это фикс симптома, а не кривая; и 3060 с «`6,634` slots» экспертного кеша (#8211), тоже без анализа hit-rate. Для 24 ГБ на карту при 5 местах
  это и есть главный неучтённый риск.
- **Нет PP + мультисессии.** Все pipelined-числа — 5090+5080, `--batch-groups 2` (2 группы × 16 строк), симметричная
  пара: #7815 (1 558.8), #7857 (2 920.5), #7861 (2 920.5). Про асимметрию PCIe (наш GPU0 — 3.0 x4) и про то, что
  prefill на первой стадии стоит на границе — ни слова.
- **Нет долгого исследования дрейфа для «не совсем точных» ускорений.** `STRATA_GDN_DEFERRED` даёт 20/64 exact
  strings на 64×160, `STRATA_NV8211` — расхождение greedy на токене 302 из 400 (RTX PRO 6000). Заявка «bit-exact»
  в остальных местах — про короткие паритет-тесты, а не про 10K+ токенов агентской сессии.
- **Нет проверки фикса 9..16 строк (#9141) на 3090 в T≥16 сборке**: фикс заявлен как «verified clean across both
  `UD-IQ4_XS` and `UD-Q4_K_XL` mixed 3-decode + 16K admit runs» — это 5090-прогон, а падало именно на sm_86.
- **Нет мультисессии с драфтером на 2 GPU.** У нас DFlash2-батч закрыт гейтом `nseg == 1`
  (`src/flash/flash_batch.cuh:806`), у них Wide-64/DFlash2 batch-MTP — тоже одиночные окна на устройство;
  ни один PR не отвечает, как драфтер уживается с M местами на двух стадиях.

## 7. Что именно проверить у себя, если брать (короткий чек-лист)

- Для #9141: измерить p99 ITL и max decode freeze при 3 активных местах + 16K промпте на нашем сплите 23/17;
  сравнить с текущими 5.57 ms фиксированной цены шага (база — `docs/SM86-PROFILE.md`).
- Для #7861: гейт 0-ULP на нашем корпусе (не rel-rms), 200+ шагов на место, и проверить flush на границе PP и при
  `FLASH_KV_ARCHIVE`/вытеснении места.
- Для #8737: собрать `draft_vocab` под наш микс (ru/en/code), померить acceptance и tok/s на 5 местах; сверить,
  что голова читается только на последней стадии.
- Для #7857: посчитать, сколько различных `(nseg, ragged, k)` форм реально встречается за час прод-трафика
  (счётчик уже есть в ключе графа) — это ответ, нужен ли padding вообще.

