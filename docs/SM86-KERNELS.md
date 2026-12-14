# SM86-KERNELS: открытые ядра под наши горячие пути (2× RTX 3090, sm_86)

Статус: ревью внешних репозиториев и наших документов, 2026-12-14. **GPU-замеров не делалось**, ничего не запускалось;
docker, GPU-очередь и `src/` не трогались — только чтение. Дата сборки: 2026-12-14.

Стенд: 2× RTX 3090 (sm_86, без FP8/FP4), 48 ГБ суммарно и **не один пул**, PCIe 3.0 x4 + 4.0 x16, P2P нет;
PP2, Qwen4-35B-A3B MoE+GDN INT6 (DenseINT8), 32 строки верификации подтверждены, value-пропорциональный
бюджет строк даёт +23 % на 4 слотах (`docs/WIDE-BATCH-POLICY.md`). Профиль шага: `ms/step = 10.71 + 0.424·rows_obs`
(R² = 0.93), фикс 5.57 мс по MTP-лестнице — `docs/SM86-PROFILE.md` §2.1, §2.3.

Пометки: **ПРОВЕРЕНО** (VERIFIED) — прочитано в коде/README/лицензии на снимке (дата и коммит указаны); **ЗАЯВЛЕНО** —
цифра автора репозитория, нами не воспроизводилась; **ВЫВЕДЕНО** — расчёт/инференс, не измерение.
Лицензии взяты из GitHub API на 2026-12-14; код — из `git clone --depth 1`:
Strata `main` 2026-12-12, llama.cpp `master` 2026-12-14, exllamav3 `master` 2026-12-13, vLLM `main` 2026-12-13,
SGLang `main` 2026-12-14, FlashInfer `main` 2026-12-13, FLA `main` 2026-12-14, causal-conv1d `main` 2026-08-20,
Marlin `master` 2024-09-04. 2026-репозитории с `sm86`/`3090` читались по README.

Наш движок: `src/flash/flash.h` включает `../kernels/{gemv,ops,sample,head4r}.cuh` (строки 31–35), ядра MoE/QSA/GDN —
`k_moe_dn_g`, `k_jobs`, `k_qsa_dec`, `k_qsa_pfsel`, `k_qsa_comb16`, `k_dn_rec_d`, `k_dn_rec_bq`.
Ниже call site указан по этим именам; там, где строку в нашем снимке подтвердить нельзя, стоит ВЫВЕДЕНО.

## 0. Что наш профиль говорит о выборе ядер (и почему не всё, что «горячее», стоит портировать)

Две части шага ведут себя по-разному:

* **Наклон 0.424 мс/строка — это трафик весов экспертов, а не арифметика.** Для R независимых строк
  ожидаемое число различных экспертов на слой `U(R) = 256·(1 − 0.96875^R)`, `dU/dR = 8·0.96875^R`
  (`docs/WIDE-BATCH-POLICY.md` §2.1). Эксперт — три матрицы 2048×512 (`H = 2048`, `INTER = 512`), 3.15 М весов;
  INT6 ≈ 0.75 Б/вес + scale ≈ 2.36 МБ. При R ≈ 14 среднее `dU/dR = 5.12` эксперта, 40 слоёв:
  `5.12 · 2.36 МБ · 40 = 483 МБ/строку`; на 936 ГБ/с это 0.52 мс, на двух картах (1.87 ТБ/с) — 0.26 мс.
  Измеренные 0.424 мс лежат внутри вилки: на 18 % ниже верхней оценки и в 1.6× выше нижней. Это ВЫВЕДЕНО,
  но сходимость по порядку величины хорошая: наклон почти целиком объясняется потоком весов экспертов.
  Значит наклон лечится только тем, что уменьшает байты на эксперта (квантование — запрещено точностью) или поднимает достижимую ПСП/перекрытие.
* **Фикс 5.57–10.71 мс — это запуски, граница PP, host и трафик плотных весов, QSA, GDN, головы.** Со строками
  он не растёт (плотные веса читаются батчем один раз), на rows = 3 это 61–72 % шага (§4.2 профиля).
  Здесь выигрыш дают слияние запусков и лучшая ПСП на плотных/голове/QSA, а не «ускорение MoE».

Таблица 0. Куда какой класс ядер бьёт:

| статья | растёт с rows? | где сидит | рычаг ядра |
|---|---|---|---|
| веса экспертов MoE | да, 0.424 мс/строка | наклон | ПСП потока экспертов, меньше лишних чтений, перекрытие dequant и MMA |
| плотные проекции (QKV/gate/o/ssm) | нет | фикс | INT8 TC, тайлинг под J = 1–8 и 9–64 |
| QSA select + attention | слабо (по строкам окна) | фикс + малая доля | rows-ядро скоров, bit-exact, top-k |
| GDN conv/scan | почти нет | фикс | wide exact-T ядра, слияние step+norm |
| голова (248k × 2048) | нет (батч) | фикс | split-K GEMV, ПСП, отказ от лишних проходов |
| запуски/граница PP/host | нет | фикс 5.57 | слияние запусков (1 launch на слой вместо 2–4) |

Практический вывод для порядка работ: **сначала MoE (наклон), потом QSA/голова/GDN (фикс)** — но у фикса
потолок меньше, и он виден только на узких ширинах (rows 3–8), где мы и так платим 5.57 мс.


## 1. Путь A: группированный MoE gate/up + down (наш `k_moe_dn_g`, план `k_jobs`)

Наш режим: 256 экспертов, top-8, 40 слоёв, `MAXM = 64` строк на запуск, INT6 веса и INT8 активации;
на 17 строках — ~107 различных экспертов на слой, т.е. в среднем **1.3 строки на эксперта**, на 64 — ~2.3.
Это важно: плита «16 токенов на эксперта» в этом режиме заполнена на 8–15 %, поэтому выигрыш даёт не ширина
плиты, а ПСП потока весов и число запусков.

### 1.1 Strata `moe_tc_kq_w64.cuh` — группированный INT8-TC MoE с детерминированным планом (редкость в открытом коде)

* Репозиторий/файл: `Niko1221/Strata`, `engine/src/kernels/cuda/moe_tc_kq_w64.cuh` (+ `s2_expert_grouped.cu`,
  `i8_expert.cuh`, `native_moe.cu`) — <https://github.com/Niko1221/Strata> (MIT, pushed 2026-12-12).
* Лицензия: MIT (GitHub API, 2026-12-14).
* Что делает: Swap-AB INT8 Tensor Core (`mma.m16n8k32` / `m16n8k16`) групповой MoE для квантованных
  экспертов; `moe_tc_kq_build_tiles_kernel` (строка 94) — 1 CTA, детерминированная префиксная сумма по активным
  группам, без атомиков и без лишней VRAM (CUDA-Graph-safe); `moe_tc_kq_gu_kernel` — 32 gate + 32 up строк ×
  ≤16 токенов на плиту, fused SwiGLU + Q8_1 прямо в `hq`, ≤19 КиБ SMEM → 4–6 CTA/SM; `moe_tc_kq_down_kernel` —
  64 выходных строки, lock-free float4 epilogue. Заголовок файла: «Blackwell sm_120 (sm_80+)», гейт
  `STRATA_Q4_OPT && STRATA_EXP_LAYOUTS && STRATA_VERIFY_MAX_T > 8` (строки 1–20).
* SM86-замер: **нет рантайм-замера**. В PR #8725 (закрыт, не смержен) авторы дают 10.974 → 6.723 мс/окно
  (1.63×) для своего нового `mode=1` («1 launch All-TC»), т.е. это не текущий `main`-вариант, на **RTX 5090 (sm_120)**; для sm_86 — только компиляция и `STACK:0, LOCAL:0`. Наш разбор этого PR —
  `docs/REF-STRATA-WIDE64.md` §3.3. То есть 1.63× — это sm_120, **не SM86**; перенос на 3090 — ВЫВЕДЕНО.
* Режим: T = 16–64 строк, экспертов до 256, K-квант GGUF (Q4_K/Q5_K/Q6_K); наш INT6 — свой формат, нужен
  dequant-адаптер (точка интеграции — функция распаковки блока в int8 перед MMA).
* Вердикт: **PORT (M)** — структура (детерминированный 1-CTA план + fused SwiGLU/Q8_1 + epilogue без атомиков)
  и сами ядра; плиту сузить под наши ~1.3 строки/эксперт (BN = 8 или 4 вместо 16), иначе 85–92 % плиты
  не заполнено. Ожидаемый эффект — §7.
* Call site: `k_moe_dn_g` (`src/flash/flash_batch.cuh`; shared-память под grouped down — `flash.h:170`),
  план `k_jobs` (`src/flash/flash_kernels.cuh:5881`), бюджет `MAXM` — `flash.h:172`.

### 1.2 llama.cpp `mmq-few` + `mmid` + `mmq-config-ampere` — эталон плиты и диспетчеризации по J

* Репозиторий/файлы: `ggml-org/llama.cpp`, `ggml/src/ggml-cuda/{mmq-few.cu,mmq-few.cuh,mmid.cu,mmid.cuh,
  moe-weighted-reduction.cu,mmq-config-ampere.cuh,mmq.cuh}` — <https://github.com/ggml-org/llama.cpp>
  (MIT, pushed 2026-12-14).
* Лицензия: MIT.
* Что делает: `mmq-few.cu` — «Few-row MMQ: int8 MMA mat-mul for 2–24 src1 columns»; блок 16 строк `src0`, варпы
  делят K кусками по 256 значений, `cp.async`-кольцо; для `MUL_MAT_ID` — одна колонночная группа на эксперта
  и CTA, при коротких строках варпы делят строки, а не K (64 строки на блок). `mmid.cu` строит компактные
  списки `ids_src1/ids_dst` и `tile_spec{expert, col_low, col_high}` — детерминированный план без атомиков.
  `mmq-config-ampere.cuh` — таблица конфигураций MMQ **под Ampere** по типу и J = 8…128 (`mmq.cuh:258` выбирает
  её для Ampere-cc — ПРОВЕРЕНО). `mmvq.cu`: `MMVQ_MAX_BATCH_SIZE = 8`, `get_mmvq_mmid_max_batch(type, cc)` —
  порог «MMVQ → few-MMQ» для `MUL_MAT_ID` (дефолт 8; Q3_K 5, IQ3_S 6, Q2_K/IQ2_S/IQ3_XXS 7).
* SM86-замер: **нет опубликованного**. Порог few-row для F8_E4M3 оттюнен в том числе на **RTX 3090 Ti**, остальные
  типы — на RTX 5090 (`mmq-few.cu`, строки ~1610–1635 — ПРОВЕРЕНО); для SM86 это значит «порог надо мерить», а не
  «брать как есть». Модель MoE на 3090 в llama.cpp работает, но пер-ядерных цифр нет.
* Режим: 2–24 колонки (токена), `MUL_MAT_ID`, K-кванты; INT6 — адаптер.
* Вердикт: **PORT (M)** — не как код, а как два элемента: (1) компактный per-expert `tile_spec` + детерминированный
  билдер (это дешёво и снимает атомики/недетерминизм), (2) таблица «тип × J → плита» на Ampere как шаблон для
  нашей INT6-таблицы. Сами квантованные декодеры не переносятся.
* Call site: тот же `k_jobs`/`k_moe_dn_g`; таблицу плит — в `src/kernels/` рядом с MoE-ядром.

### 1.3 ExLlamaV3 `exl3_moe_coop_dp4a` — dp4a-фолбэк для «холодных»/мелких работ

* Файлы: `turboderp-org/exllamav3`, `exllamav3/exllamav3_ext/quant/{exl3_moe.cu,exl3_moe_coop.cu,
  exl3_moe_coop_dp4a.cu,coop_autotune.cu,exl3_kernel_map.cu}` — <https://github.com/turboderp-org/exllamav3>
  (MIT, pushed 2026-12-13).
* Лицензия: MIT; README: поддерживаются NVIDIA Turing `sm_75` и новее → SM86 в матрице (ПРОВЕРЕНО).
* Что делает: coop-вариант MoE на `__dp4a` с автотюном по форме; `exl3_kernel_map.cu` содержит ветку `CC_AMPERE`
  и выбор плиты по `size_m/size_k/size_n`, occupancy и SMEM (ПРОВЕРЕНО).
* SM86-замер: **нет**; на 3090 ExLlamaV3 работает (README), но пер-ядерных чисел авторы не публикуют.
* Режим: маленький batch (1–8), dp4a-путь для холодных экспертов/малого числа строк.
* Вердикт: **EVALUATE** — как второй путь для случаев «1 строка на эксперта» (у нас таких много: 1.3), если INT8-MMA
  на таких плитах проигрывает dp4a из-за недозаполнения; сначала сравнить на одном слое.
* Call site: `k_moe_dn_g`, ветка «мало строк на job».

### 1.4 Что по MoE не портировать

* **vLLM Triton fused MoE** (`vllm/model_executor/layers/fused_moe/experts/triton_moe.py`, Apache-2.0, vLLM
  `main` 2026-12-13): в дереве 383 JSON-конфига (`.../fused_moe/configs/`), **ни одного для RTX 3090** (ПРОВЕРЕНО);
  на SM86 поедет дефолтная конфигурация, а на наших формах (1.3 строки/эксперт) Triton-MoE проигрывает
  сгруппированному CUDA. **SKIP**.
* **KTransformers** (`kvcache-ai/ktransformers`, Apache-2.0, 2026-12-13): `kt-kernel/` — CPU/AMX и оффлоад
  экспертов; наши эксперты все на картах (`MASTER.md` §«отклонено: кэш и выгрузка экспертов»). **SKIP**.
* **`DaveByteAI/nano-cuda-moe`** (Apache-2.0, 2026-11-12): трёхступенчатый MoE VRAM/RAM/NVMe — не наш случай
  (48 ГБ не пул, но все эксперты на картах). **SKIP**.
* **`rwkeyes/Strata_Dirigo`** (MIT, 2026-12-11): «SK3 expert-GEMV LUT, +10 % decode» — в README ветки
  `release/0.2.29` прямо сказано: LUT **HIP-only, CUDA-аналога нет** (ПРОВЕРЕНО). **SKIP** для SM86.

### 1.5 2026-репозитории с `sm86`/`3090`, которые дают MoE-цифры (для калибровки ожиданий)

Все — ЗАЯВЛЕНО авторами, не воспроизводилось; полезны как верхняя граница того, что даёт порт kernels+политики:

| репозиторий (лицензия, дата) | что сделано на sm_86 | цифры |
|---|---|---|
| `zongxinqian/strata-ampere` (MIT, 2026-12-07) | форк Strata: TP2+EP2 на двух 3080 20 ГБ, все новые CUDA-ядра «0 spill», INT8 TC | decode 156.7 tok/s против 70.2–88.1 у upstream (**+31…+41.5 %**); 130.9 tok/s на 64-слойном loop; 21/21 SHA256 |
| `migk153/BasaltFit-Ampere` (MIT, 2026-12-14) | FITQ-MMQ INT8 Tensor Core на sm_86, `hc_read_ada` | 4K decode **+48.4/+92.3 %**, 4K prefill **+58.1/+68.4 %** (к своему baseline) |
| `JakeATX/llamAmpere` (MIT, 2026-12-14) | форк llama.cpp: sm_86-ядра MoE gating, grouped down-projection, attention output prep, FA fixup | 100K decode 141.8 tok/s (Inkling 5.4 bpw, 3090 Ti); пер-ядерной разбивки нет |
| `ildargiv/basalt-3060-12gb` (MIT, 2026-12-11) | Basalt на одной 3060 | 56–84 tok/s Qwen4-35B-A3B (MTP) |
| `palmfuture/Qwen4-35B-A3B-EXL3-SM86` (Apache-2.0, 2026-12-12) | EXL3 на 2–4×3060: TP4/TP2+EP, QSA, GDN, lm_head | decode en 1s **+5.9 %**, 8s **+7.1 %**; QSA-скоринг по картам: prefill 490K **+14.2 %** |

Мораль для нас: даже «полный форк под sm_86» даёт двузначные проценты E2E, а пер-ядерные 1.6× — только на
отдельных ядрах и часто на другой архитектуре. Поэтому в §7 ожидания по шагу скромнее, чем в README.


## 2. Путь B: QSA (скоринг блоков + выбор + внимание) — `k_qsa_dec`, `k_qsa_pfsel`

Наши QSA-слои: полное внимание каждый 4-й слой, 10 слоёв из 40, бюджет 2048 позиций, индексатор
(`MASTER.md:565`). Значит на шаг приходится 10 слоёв скоринга блоков + top-k + разреженное внимание;
при 17 строках это заметная, но не доминирующая статья фикса.

### 2.1 Strata `qsa_select.cu::block_scores_rows_kernel` — **единственный кандидат с замером на SM86**

* Репозиторий/файл: `Niko1221/Strata`, `engine/src/kernels/cuda/qsa_select.cu`: `block_scores_rows_kernel`
  (строка 2197), диспетчеризация NQ = 1..4 (строки 3368–3370), гейт `STRATA_QSA_ROWS=1`; документация —
  `docs/QSAROWS.md` — <https://github.com/Niko1221/Strata> (MIT, 2026-12-12).
* Лицензия: MIT.
* Что делает: держит срезы NQ запросов (4 головы × 4 float на lane) в регистрах и сводит произведения четырёх
  голов шестью шаффлами вместо двадцати, сохраняя ровно те же пары сложений `warp_sum` (xor 16 → 8 → 4 → 2 → 1),
  что и multi-ядро. Заявлено и проверено у них `memcmp`-побитово: 8 кейсов на карту, 0 расхождений.
* SM86-замер (**ПРОВЕРЕНО**, `docs/QSAROWS.md`): RTX 3060 (sm_86), 131k контекст, µs на вызов `qsa_block_scores`:
  multi 73.4 / 109.4 / 151.9 / 193.5 при T = 1/2/3/4; rows-ядро 63.3 / 75.5 / 98.0 / 130.2; цена строки
  +40.0 → **+22.3 µs** (в 1.8× меньше). E2E на их стенде (3060 + 2080 Ti, layer split, 8 QSA-слоёв на второй карте):
  −0.09/−0.37 мс на окно, **+3.2 % / +0.1 %** tok/s, текст идентичен.
* Режим: NQ = 1..4 запроса на вызов; больше 4 — их multi-ядро.
* Вердикт: **PORT (S)** — самый дешёвый и самый доказанный порт: чистая замена скоринг-ядра с сохранением
  порядка редукции. У нас 32+ строки, поэтому вызывать по 4 строки (8 вызовов) или сразу брать wide-вариант
  из 2.2; на 4 строках выигрыш ~30 %, на 32 — зависит от того, во что упирается наш скоринг.
* Call site: `k_qsa_dec`/скорер блоков (`flash.h:109,2189`), гейт в духе `FLASH_QSA_ROWS`; проверка — наш
  `PARITY.md`-гейт (побитовое сравнение скоров/ids на T = 1..4).

### 2.2 Strata PR #8725 `block_scores_wide_l8_kernel` — wide-версия 9–64 строк

* Файл: `qsa_select.cu` в PR #8725 (<https://github.com/Niko1221/Strata/pull/8725>, закрыт 2026-12-09, не смержен;
  в `main` его нет — ПРОВЕРЕНО по дереву).
* Что делает: тот же 0-ULP скоринг для `nq = 9..64` при `active_blocks <= 0`; «strided» раскладка `{k8, k8+16,
  k8+8, k8+24}` под те же xor-уровни.
* SM86-замер: **нет** (только компиляция); на RTX 5090 0.720 → 0.243 мс (2.97×).
* Вердикт: **EVALUATE** — брать отдельным патчем, если профиль покажет, что при 17–32 строках скор режется
  временем, а не пропускной; проверить `memcmp` на нашем индексаторе до включения.
* Call site: тот же скорер, ветка `rows > 4`.

### 2.3 llama.cpp `lightning-indexer.cu` — индексер на MMA, 8 токенов на плиту

* Файл: `ggml/src/ggml-cuda/lightning-indexer.cu` (MIT, 2026-12-14); `#define LIGHTNING_INDEXER_TILE_TOKENS 8`,
  `lightning_indexer_kernel_mma<WARPS,K_VECS,N_EMBD,N_HEAD,TYPE_K>`; Q, K (квантованный), W веса индексера, M маска.
* Что делает: считает score(Q·K) с весами и маской одним MMA-ядром на плиту из 8 токенов — концептуально то же,
  что наш QSA-скоринг, но с батчированием токенов и поддержкой квантованных K.
* SM86-замер: **нет**; ядро общее CUDA (не Hopper-only), на sm_86 компилируется.
* Режим: 8+ токенов на плиту (у нас 32 — подходит), N_EMBD/N_HEAD кратны 16.
* Вердикт: **EVALUATE** — как вторая реализация скоринга, если 2.1/2.2 не хватит: у нас другие раскладки
  (`pooled`/`dead`), интеграция дороже, чем выглядит.
* Call site: `k_qsa_pfsel`/скорер, замена только внутреннего цикла.

### 2.4 Что по QSA не портировать

* **vLLM DSA** (`vllm/csrc/attention/dsa/{topk,fused_mqa_topk}/`, Apache-2.0, 2026-12-13): `fused_mqa_topk`
  тянет `deep_gemm_compat.cuh` — путь DeepGEMM (FP8/Hopper; ВЫВЕДЕНО по имени и зависимости), на GA102 это
  эмуляция; **SKIP**.
* **FlashInfer sparse attention** (Apache-2.0, 2026-12-13): их sparse — block-sparse/variable-block-sparse
  (README строка 35), не наш `psel/dec`-формат; интеграция дороже выигрыша, **SKIP**. Таблица поддержки у них
  включает «Ampere SM 8.0, 8.6 — A100, A10, RTX 30 series» (README строка 68) — то есть дело не в арх, а в формате.
* **ExLlamaV3 `dsa_topk.cu`** (MIT, 2026-12-13): top-k для sparse attention; можно взять только выделение top-k,
  если наш `k_qsa_pfsel` упирается в выбор, а не в скор — **EVALUATE (S)**, эффект мал.

## 3. Путь C: GDN conv/scan — `k_dn_rec_d`, `k_dn_rec_bq`

По нашим измерениям GDN стоит **50–100 мкс на шаг** (`MASTER.md:604`), т.е. 0.3–0.6 % шага при 17 мс; коммит
состояния уже отложенный и бесплатный (состояние двигают только принятые строки, `k_dn_rec_bq`,
`flash_batch.cuh:199–262`). Поэтому GDN — статья фикса с малым потолком, и порт оправдан только если `ncu`
покажет больше (например, на 32–64 строках).

### 3.1 llama.cpp `gated_delta_net.cu` — тот же verify/commit, но с rollback-слотами и прологом

* Файлы: `ggml/src/ggml-cuda/{gated_delta_net.cu,gated_delta_net.cuh,gated-delta-net-mma.cu,gated-delta-net-mma.cuh}`
  (MIT, 2026-12-14).
* Что делает: fused-ядро GDN с `gdn_replay_args` (`n_pend`, `keep`), кэшем `ggml_cuda_gated_delta_net_fused_cache`
  (rollback-слоты), прологом (rms_norm q/k + scale, sigmoid beta, softplus(alpha+dt)·a) и опциональной записью
  входов k/v/g/beta в pending-строки. То есть ровно наша схема «верифицируем без записи состояния, коммитим
  принятый префикс», но обобщённая на K слотов отката (ПРОВЕРЕНО по `.cuh`).
* SM86-замер: **нет**; ядро общее CUDA (float4/`__shfl`, без Hopper-only путей), на sm_86 компилируется.
* Режим: любое T (у нас потолок 64), S = 128, H_k/H_v как в конфиге; наш GDN — S = 128, HK = 16, HV = 48
  (`docs/GDN_CONTRACT.md`).
* Вердикт: **PORT (M)** — как эталон структуры verify/commit и как готовое ядро для ветки «много строк»;
  у нас уже есть отложенный коммит, так что брать надо не мотивацию, а реализацию prologue+replay без лишних
  проходов по state.
* Call site: `k_dn_rec_d` (`flash.h:2426`), `k_dn_rec_bq` (`flash_batch.cuh:199–262`).

### 3.2 Strata `fused_gdn.cu` + wide gate/beta

* Файлы: `engine/src/kernels/cuda/{fused_gdn.cu,gdn.cu,native_gdn.cu,native_gdn_preprocess.cu,megakernel_gdn.cu}`
  (MIT, 2026-12-12). `gdn_step_norm_kernel<SILU>`: S = 128, RG = 4, читает state, q, k, v, gate, beta, z, gamma,
  пишет y — состояние + норм в одном ядре; флаг SILU для Qwen3.6/qwen35moe (ПРОВЕРЕНО, шапка файла).
* Wide-ветка `gdn_ab_wide_kburst_kernel` — из PR #8725: T = 9..64, `n_embd % 256 == 0`, 0-ULP к single-token,
  `STACK:0, LOCAL:0` на sm_86; замер 1.160 → 0.276 мс (4.20×) **на RTX 5090**; на sm_86 — только компиляция.
* Вердикт: **EVALUATE** для wide gate/beta (если у нас gate/beta — отдельный запуск, его можно слить с шагом
  состояния), иначе оставить как есть: наш GDN уже 0.3–0.6 % шага.
* Call site: `k_dn_rec_d`, преффузия gate/beta.

### 3.3 causal-conv1d — 4-tap conv + SiLU, почти наш conv

* Файлы: `Dao-AILab/causal-conv1d`, `csrc/{causal_conv1d_update.cu,causal_conv1d_fwd.cu,causal_conv1d_common.h}`
  (BSD-3-Clause, pushed 2026-08-20).
* Что делает: depthwise causal conv1d, K = 2/3/4, fp32/fp16/bf16, опционально SiLU; `update` — пошаговый
  decode-вариант с состоянием. Наш conv: 4 тапа, SiLU, C = 10 240 каналов (`docs/GDN_CONTRACT.md`).
* SM86-замер: **нет**; в README только API и предпосылки сборки (бенчмарк-таблицы нет), на sm_86 компилируется.
* Вердикт: **EVALUATE (S)** — замена `k_dn_conv`-подобного ядра; выигрыш ограничен долей conv в GDN
  (у Strata `gdn_conv_l2_multi` = 0.17 мс из 2.15 мс GDN на T = 64), у нас — единицы процентов шага.
* Call site: conv-часть GDN (`k_dn_*`, `flash.h`).

### 3.4 Что по GDN не портировать

* **FLA** (`fla-org/flash-linear-attention`, MIT, 2026-12-14): `fla/ops/gated_delta_rule/*` — Triton chunk/
  fused_recurrent, ориентированы на prefill/обучение; в `docs/GDN_CONTRACT.md` прямо сказано, что FLA группирует
  value-головы иначе (vh/3), нужен адаптер раскладки; для decode на 2–8 строках Triton-оверхед больше выигрыша.
  **SKIP для decode**, **EVALUATE для prefill** (не наш горячий путь).
* **SGLang ReplaySSM** (`python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py`,
  Apache-2.0, 2026-12-14; порт vLLM-референса, RFC #28511): реконструирует выход верификации без материализации
  состояния, коммит — раз в L токенов. Сильно: но (а) наш коммит уже отложенный и стоит ~1 % (`k_dn_rec_bq`),
  (б) реконструкция `(I+A)^{-1}` меняет порядок округления FP32 — против нашего parity-гейта, (в) Triton на SM86.
  **SKIP**, следить за обновлениями.
* **vLLM `csrc/gdn/`** — CUDA-ядра GDN (Apache-2.0); можно смотреть как третий референс, но у нас свой путь;
  отдельного выигрыша не обещает. **EVALUATE (чтение)**.


## 4. Путь D: split-K GEMV для роутера и головы (`head4r.cuh`, `gemv.cuh`)

Арифметика, чтобы не портировать не то: голова 248 320 × 2048, INT6 ≈ 0.75 Б/вес → **381 МБ на шаг**; при 936 ГБ/с
это пол 0.41 мс (2.4 % шага на 17 строках и 4.5 % на 3). Роутер 256 × 2048 = 0.5 М весов ≈ 0.4 МБ — им можно
пренебречь по трафику, но не по запускам: если он запускается на строку, 17 запусков × ~5 мкс = 85 мкс фикса.
**Важно:** наши 0.424 мс/строка — это не голова (она батчится), а новые эксперты (§0); путать эти две статьи
нельзя, иначе порт split-K GEMV «на наклон» не даст ничего.

### 4.1 ExLlamaV3 `exl3_gemv*` + `exl3_kernel_map.cu` — готовый выбор ядра по форме и arch

* Файлы: `exllamav3/exllamav3_ext/quant/{exl3_gemv.cu,exl3_gemv_int8.cu,exl3_gemv_fp32.cu,exl3_kernel_map.cu,
  coop_autotune.cu}`, `exllamav3/exllamav3_ext/arch.cuh` (MIT, 2026-12-13).
* Лицензия: MIT; README: Turing `sm_75` и новее. `arch.cuh`: «EXL3 was written against sm_80+», `dp4a`/`ldmatrix`
  без гейтов, SMEM по умолчанию — значение sm_86 (90 КБ) (ПРОВЕРЕНО).
* Что делает: семейство GEMV (EXL3/int8/fp32) + `select_gemm_shape(cc, size_m, size_k, size_n, K, ...)` с явной
  веткой **CC_AMPERE**: при K ≤ 4 и `mod_256` — плиты 2/3, при `size_n < 4096` — 2/3, шире — 3/4 (ПРОВЕРЕНО,
  `exl3_kernel_map.cu:108–150`, ветка `CC_AMPERE` 119–135). То есть у них выбор плиты/ядра для Ampere — не
  «дефолт», а отдельная таблица.
* SM86-замер: **нет** пер-ядерных; на 3090 ExLlamaV3 работает.
* Режим: ncols 1–8 (GEMV), K — битрейт; наш INT6 — адаптер декодера.
* Вердикт: **PORT (M)** — взять `select_gemm_shape`-подход (таблица форма → ядро/плита, occupancy-запрос в рантайме)
  и split-K схему GEMV для головы; сам EXL3-декодер не переносится.
* Call site: `src/kernels/head4r.cuh` (include `flash.h:35`), `src/kernels/gemv.cuh` (`flash.h:31`).

### 4.2 Marlin — striped split-K, замер на A10 = sm_86

* Репозиторий/файлы: `IST-DASLab/marlin`, `marlin/marlin_cuda_kernel.cu` (Apache-2.0, pushed 2024-09-04);
  копия в vLLM: `vllm/csrc/quantization/marlin/{marlin.cu,marlin_template.h,marlin_mma.h}` и
  `vllm/csrc/moe/marlin_moe_wna16/marlin_template.h` (Apache-2.0, vLLM 2026-12-13).
* Что делает: FP16×INT4/INT8 GEMM с «striped» разбиением, асинхронными загрузками весов, split-K редукцией в
  L2/выходном буфере, reshuffle весов и scales офлайн; рассчитан на batch 1–32.
* SM86-замер: **есть, но чужой формат** — README, бенчи на **NVIDIA A10 (GA102, sm_86)**: ~3.87× к FP16 на
  batch 1 и «near-ideal» до batch 16–32, groupsize 128. Это замер SM86, но INT4, не наш INT6.
* Режим: M = 1–32, большие N; для головы (M = 17, N = 248k) подходит по форме, но нужен int8-вариант
  (`marlin_moe_wna16`, судя по имени — weight-only с 16-бит активацией; проверить при порте) и наш dequant.
* Вердикт: **EVALUATE (M)** — портировать не ядро, а расписание split-K и «striped» разбиение; ожидание по
  голове — как в §7.3.
* Call site: `head4r.cuh`, GEMV головы.

### 4.3 llama.cpp: трёхступенчатая диспетчеризация по числу строк

* Файлы: `ggml/src/ggml-cuda/{mmvq.cu,mmvq.cuh,mmq-few.cu,mmq.cu,mmq-config-ampere.cuh}` (MIT, 2026-12-14).
* Что делает: `MMVQ_MAX_BATCH_SIZE = 8` — до 8 строк `MUL_MAT_ID` идёт в MMVQ; выше — few-row MMQ (2–24);
  `get_mmvq_mmid_max_batch(type, cc)` задаёт порог по типу/арх; дальше — MMQ с Ampere-таблицей по J.
* SM86-замер: **нет**; пороги для большинства типов оттюнены на 5090, для F8_E4M3 — в т.ч. на 3090 Ti.
* Вердикт: **PORT (S)** — только логика выбора (какое ядро при rows ≤ 8 / 9–24 / ≥ 25), с нашей перетюнкой
  на 3090 по нашим трём ширинам.
* Call site: `gemv.cuh` / `head4r.cuh`, диспетчер по `rows`.

### 4.4 Что по GEMV не портировать

* **FlashInfer GEMM/MoE** (Apache-2.0, 2026-12-13): SM86 в матрице поддержки есть, но GEMM-бэкенды — CUTLASS/
  cuBLAS-класс, они про M ≥ 64; на M = 17 мы упрёмся в ПСП, а не в плиту. **SKIP для головы** (их sampling —
  отдельный вопрос, см. §5).
* **cuBLAS/cuBLASLt split-K** — не открытый код и не портируется; как baseline для A/B годится.

## 5. Путь E: мелкие per-row ядра на границе шага (`ops.cuh`, `sample.cuh`)

* llama.cpp: `ggml/src/ggml-cuda/{norm.cu,rope.cu,argmax.cu,top-k.cu,set-rows.cu,getrows.cu,sumrows.cu,
  softmax.cu,cumsum.cu,scale.cu}` (MIT, 2026-12-14) — простые ядра с шаблонами под 1–64 строки.
* Что даёт: не «ускорение ядра», а меньше запусков и меньше промежуточных записей, если слить rmsnorm+rope+
  argmax/выбор в один-два запуска. Ожидание: 0.05–0.15 мс фикса (§7.4), т.е. 0.5–1.5 % на узких ширинах.
* SM86-замер: **нет**; ядра тривиальные, риск только в семантике (наш `PARITY.md`).
* Вердикт: **EVALUATE (S)** — брать не код, а шаблон «один запуск на строку-независимый шаг»; наши
  `src/kernels/ops.cuh` (`flash.h:32`) и `src/kernels/sample.cuh` (`flash.h:34`).
* Отдельно: `moe-weighted-reduction.cu` (llama.cpp) — слияние взвешенной суммы выходов экспертов в epilogue MoE;
  у нас это делает `k_moe_dn_g`/combine, поэтому полезно только как референс.

## 6. Сводная таблица

| # | путь | кандидат (repo/file) | лиц. | SM86-замер | режим | вердикт |
|---|---|---|---|---|---|---|
| 1 | MoE | Strata `moe_tc_kq_w64.cuh` | MIT | нет (5090: 1.63×) | T 16–64, 256 экспертов | **PORT (M)** |
| 2 | MoE | llama.cpp `mmq-few.cu` + `mmid.cu` + `mmq-config-ampere.cuh` | MIT | нет | 2–24 строки, MUL_MAT_ID | **PORT (M)** (план + таблица) |
| 3 | MoE | ExLlamaV3 `exl3_moe_coop_dp4a.cu` | MIT | нет | batch 1–8 | EVALUATE |
| 4 | MoE | vLLM Triton MoE | Apache-2.0 | нет 3090-конфигов | ≥64 строк | SKIP |
| 5 | MoE | KTransformers `kt-kernel/` | Apache-2.0 | — | CPU/AMX | SKIP |
| 6 | QSA | Strata `qsa_select.cu::block_scores_rows_kernel` | MIT | **RTX 3060 (sm_86): 193.5 → 130.2 µs при T=4** | NQ 1–4 | **PORT (S)** |
| 7 | QSA | Strata PR #8725 `block_scores_wide_l8_kernel` | MIT (PR) | нет (5090: 2.97×) | nq 9–64 | EVALUATE |
| 8 | QSA | llama.cpp `lightning-indexer.cu` | MIT | нет | 8 токенов/плита | EVALUATE |
| 9 | QSA | vLLM DSA `fused_mqa_topk` | Apache-2.0 | нет (FP8/DeepGEMM) | — | SKIP |
| 10 | GDN | llama.cpp `gated_delta_net.cu` | MIT | нет | T ≤ 64, S=128 | **PORT (M)** |
| 11 | GDN | Strata `fused_gdn.cu` + wide `gdn_ab_wide_kburst` | MIT | нет (5090: 4.20×) | T 9–64 | EVALUATE |
| 12 | GDN | causal-conv1d `causal_conv1d_update.cu` | BSD-3 | нет | k=4, decode | EVALUATE |
| 13 | GDN | FLA `fla/ops/gated_delta_rule/*` | MIT | нет | prefill | SKIP (decode) |
| 14 | GDN | SGLang `gdn_replayssm_spec_decode.py` | Apache-2.0 | нет | линейные цепочки | SKIP |
| 15 | head | ExLlamaV3 `exl3_gemv*.cu` + `exl3_kernel_map.cu` | MIT | нет | ncols 1–8 | **PORT (M)** |
| 16 | head | Marlin `marlin_cuda_kernel.cu` | Apache-2.0 | A10 (sm_86): ~3.87× INT4, bs ≤ 16–32 | M 1–32 | EVALUATE |
| 17 | head | llama.cpp MMVQ/few/MMQ dispatch | MIT | нет | rows 1–24 | EVALUATE |
| 18 | head | FlashInfer GEMM/MoE | Apache-2.0 | нет | M ≥ 64 | SKIP |
| 19 | периф. | llama.cpp `norm/rope/argmax/top-k/set-rows` | MIT | нет | 1–64 строк | EVALUATE |
| 20 | — | Machete (vLLM `csrc/quantization/machete`) | Apache-2.0 | нет: SM90 TMA/WGMMA | — | **SKIP** |


## 7. Порядок портирования по ROI (max 4)

Ожидания ниже — ВЫВЕДЕНО из нашего профиля (§0) и замеров кандидатов; «эффект» — доля времени шага, не
tok/s. Перед портом обязателен профиль: `ncu`/CUPTI на `k_moe_dn_g`, `k_qsa_dec`, `head4r` при rows = 3/17/33
(`FLASH_PPB_PROF=1`), иначе вилка остаётся вилкой.

### 7.1 (1) MoE: INT8-TC grouped + детерминированный план — единственное, что бьёт в наклон

* Что портировать: структуру `moe_tc_kq_w64` (1-CTA префиксный план → `tile_spec`, fused SwiGLU+Q8_1, lock-free
  epilogue) + компактные `ids`/`tile_spec` из `mmid.cu` + таблицу плит по J из `mmq-config-ampere.cuh`; плиту
  сузить до 8 строк (у нас 1.3 строки/эксперт), dequant INT6 — свой.
* Почему первым: наклон 0.424 мс/строка — это трафик новых экспертов; при 17 строках на MoE приходится
  ~7.2 мс из 17.0 (42 %), при 33 — ~14 мс из 24.7 (57 %) — ВЫВЕДЕНО из модели профиля. Плюс тот же патч
  снимает ~80 запусков MoE на шаг (по 2 на слой), т.е. часть фикса 5.57 мс.
* Эффект (ВЫВЕДЕНО): **−3…−6 % на 17 строках, −5…−9 % на 33, −1…−4 % на 3** (на 3 — почти весь из фикса).
  Условие: ПСП потока экспертов сейчас 65–80 % (оценка §0), после — 85–90 %. Если `ncu` покажет ≥90 % уже сейчас — порт
  не нужен, и это главный результат проверки.
* Цена/риск: **M**; parity — INT8 TC копит в int32 (точно), но порядок применения блочных scales и float-суммы
  обязан совпасть; гейт — `memcmp` по T = 1/17/33 (метод Strata, `docs/REF-STRATA-WIDE64.md` §2.1) или
  `rel_rms ≤ 2e-3`, как у них для MoE.
* Критерий приёмки: время `k_moe_dn_g` −15 %, шаг −3 % на 17, ни одного нового спилла, гейт `PARITY` зелёный.

### 7.2 (2) QSA: rows-ядро скоринга — самый доказанный порт (замер на sm_86)

* Что: `block_scores_rows_kernel` (NQ ≤ 4) на наш скорер блоков; для 32 строк — 8 вызовов или wide-вариант
  из PR #8725, если 8 вызовов дороги.
* Почему вторым: единственный кандидат, у которого замер именно на sm_86 (RTX 3060) и побитовая эквивалентность:
  цена строки +40.0 → +22.3 µs, T=4: 193.5 → 130.2 µs.
* Эффект (ВЫВЕДЕНО): QSA — 5–8 % шага (аналог 7.7 % у Strata на T=64); ускорение только скоров даёт
  **−0.5…−1.5 % шага**; на 32+ строках — до −2 %, если наш скорер упирается в шедулинг, а не в ПСП.
* Цена/риск: **S**; гейт — `memcmp` скоров и top-k ids на T = 1..4, затем A/B на 131k.

### 7.3 (3) Голова: split-K GEMV + выбор ядра по числу строк

* Что: split-K/persistent GEMV по образцу `exl3_gemv` + диспетчер «MMVQ ≤ 8 / int8-MMA 9–24 / MMQ ≥ 25» +
  Ampere-таблица плит (exllamav3 `select_gemm_shape`, llama.cpp `mmq-config-ampere`).
* Почему третьим: пол головы — 381 МБ весов на шаг = 0.41 мс (2.4 % шага на 17 и 4.5 % на 3). Если сейчас
  `head4r` даёт 0.55–0.7 мс, есть 0.15–0.3 мс; на узких ширинах это самая большая из «фиксовых» статей
  после запусков.
* Эффект (ВЫВЕДЕНО): **−1…−2.5 % на 3 строках, −0.6…−1.5 % на 17**; на 33 доля головы падает до 1.7 %, так что
  −0.6…−1.2 %.
* Цена/риск: **M** (нужен профиль головы: батчится ли она — если да, пол 0.41 мс и бороться не с чем).

### 7.4 (4) GDN и периферия шага

* Что: wide gate/beta (Strata `gdn_ab_wide_kburst`, T = 9..64, 0-ULP) + conv (causal-conv1d `update`) + слияние
  мелких ядер (`ops.cuh`, `sample.cuh`) в один-два запуска.
* Почему последним: у нас GDN 50–100 мкс/шаг (`MASTER.md:604`) = 0.3–0.6 %; даже 4× на gate/beta даёт 0.1–0.3 %.
  Слияние запусков на границе шага — 0.05–0.15 мс фикса.
* Эффект (ВЫВЕДЕНО): **−0.5…−1.5 % на 3–8 строках, −0.2…−0.6 % на 17**.
* Цена/риск: **S/M**; делать только если `ncu` покажет GDN > 5 % шага (вероятно при 32–64 строках).

| приоритет | что | эффект на шаг (ВЫВЕДЕНО) | уверенность | цена | первый замер |
|---|---|---|---|---|---|
| 1 | MoE INT8-TC grouped + план | −3…−6 % (17), −5…−9 % (33) | средняя (нет SM86-замера ядра) | M | ПСП `k_moe_dn_g` в ncu |
| 2 | QSA rows-ядро | −0.5…−1.5 % | высокая (замер sm_86 + memcmp) | S | цена строки скорера |
| 3 | split-K GEMV головы | −0.6…−1.5 % (17), −1…−2.5 % (3) | средняя | M | время `head4r` |
| 4 | GDN wide + слияние | −0.2…−0.6 % (17), −0.5…−1.5 % (3) | низкая | S/M | доля GDN в шаге |

## 8. Что не портировать на SM86

Ниже — не «плохие» ядра, а те, что на GA102 либо не запустятся, либо проиграют нашему коду. Для каждого —
причина и где это видно в коде.

* **Machete** (vLLM `csrc/quantization/machete/`, Apache-2.0): требует Hopper — `SM90_TMA_LOAD`,
  `CUTLASS_SM90_COLLECTIVE_BUILDER_SUPPORTED`, WGMMA (`machete_mainloop.cuh:199–332`, ПРОВЕРЕНО). На sm_86 не
  компилируется по назначению; у отдельного `IST-DASLab/Machete` README на `main`/`master` 2026-12-14 отдаёт 404,
  GitHub API не возвращает метаданных (ПРОВЕРЕНО).
* **DeepGEMM / FP8 GEMM и всё, что на нём** (vLLM DSA `fused_mqa_topk`, DeepGEMM-пути vLLM/SGLang): у GA102 нет
  FP8-тензорных блоков; эмуляция FP8 через FP16/INT8 медленнее INT8 и меняет округление. Это же — причина не
  брать `dsa_topk`/`fused_mqa_topk` для QSA.
* **NVFP4/FP4-ядра**: адресованы sm_100/sm_120. У Strata `nvfp4_decode_sm120.cu` — по имени и по гейту
  (`sm120_series.hpp`); в llama.cpp NVFP4-ветка `mmq-few` включается только при `blackwell_mma_available(cc)`
  (ПРОВЕРЕНО, `mmq-few.cu:1611–1635`). На 3090 — нет.
* **PDL (programmatic dependent launch)**: атрибут `cudaLaunchAttributeProgrammaticStreamSerialization` — sm_90+;
  у нас уже отклонён (`MASTER.md:588`).
* **TMA / thread-block clusters / DSMEM / `tcgen05` / WGMMA**: sm_90+ (TMA, WGMMA) и sm_100+ (`tcgen05`); на
  sm_86 эквивалента нет, `cp.async` (16 Б) — есть, им и пользуемся.
* **FlashMLA / MLA-ядра Hopper** (в т.ч. `mla_latent_attn*` у Strata — компилируются под несколько арх, но для
  нашего QSA не нужны).
* **vLLM Triton fused MoE**: в дереве 383 конфига, ни одного под RTX 3090 (ПРОВЕРЕНО); на SM86 — дефолт,
  который на 1.3 строки/эксперт проигрывает сгруппированному CUDA.
* **KTransformers `kt-kernel`**: CPU/AMX-путь и оффлоад экспертов; у нас все эксперты на картах.
* **SGLang ReplaySSM** (`gdn_replayssm_spec_decode.py`): наш коммит уже отложенный и стоит ~1 %; реконструкция
  `(I+A)^{-1}` меняет порядок FP32-округления (против parity-гейта), а на SM86 это ещё и Triton.
* **FLA (`fla/ops/gated_delta_rule/*`) для decode**: Triton + иная группировка value-голов (`docs/GDN_CONTRACT.md`);
  для prefill — EVALUATE, но это не наш горячий путь.
* **Strata SK3 expert-GEMV LUT** (`rwkeyes/Strata_Dirigo`): HIP-only, CUDA-аналога нет (README ветки
  `release/0.2.29`, строка 137 — ПРОВЕРЕНО).
* **`nano-cuda-moe` / EXL3-SM86 P2P index pool / strata-ampere 50.86 GB/s P2P**: требуют P2P или одной
  большой карты; у нас P2P нет, 48 ГБ не пул. Читать идеи можно, портировать транспорт — нет.
* **Strata Wide-64 PR #8725 целиком**: закрыт, не смержен, цифры только с RTX 5090 (sm_120), включается
  `STRATA_VERIFY_MAX_T > 8` + `STRATA_EXP_LAYOUTS` + `STRATA_Q4_OPT`; брать можно только отдельные ядра
  (QSA rows — уже в `main`; wide scores — по желанию), а не стек.


## 9. Риски, протокол проверки и что мерить

1. **Гейт тестов не переснимался на HEAD** (`RESULTS.md` §3.9: 30 ctest + 19 python сняты на `68e7021`/`9d9739d`,
   на `c179350` — нет). Перед любым портом переснять базу, иначе «стало быстрее» может означать «стало иначе».
2. **Parity.** Для каждого перенесённого ядра — `memcmp` на T = 1 против T = 17/33 (метод Strata: сравнение с
   раздельными вызовами того же ядра и с 3 реплеями захваченного графа), плюс token-id паритет на 300–400
   токенах. Для MoE, если побитово не выходит, — `rel_rms ≤ 2e-3` как у Strata, но это отдельное решение.
3. **INT8 TC и порядок сумм.** `mma.s8.s8.s32` копит целочисленно точно, но блочные scales применяются float'ом;
   порядок «int32-сумма блока → float-накопление по блокам» обязан совпасть с текущим. Это главный источник
   near-tie флипов; проверять на нашем `PARITY.md`, а не текстом.
4. **CUDA graph.** Новые ядра должны захватываться: без host-sync, без `cudaMalloc` на шаге, динамическая
   shared memory — через `cudaFuncSetAttribute` один раз. На sm_86 максимум динамической SMEM ~99 КБ; наш
   `k_moe_dn_g` уже упирался в 48 КиБ при `MAXP = MAXM = 64` (`RESULTS.md:422`) — новые плиты обязаны влезть.
5. **PP2 23/17.** Запуски считаются на стадию; ядро, оптимизированное под 17 строк на одной стадии, может
   простаивать на другой. A/B — на обеих стадиях, с `FLASH_PPB_PROF=1`.
6. **Нет P2P / 48 ГБ не пул.** Никаких кросс-карточных ядер, «unified index pool», EP-обменов через P2P:
   PCIe 3.0 x4 на GPU0 — это не транспорт для экспертов. Всё, что в 2026-форках держится на P2P (`strata-ampere`,
   `EXL3-SM86`), для нас — чтение идей, не порт.
7. **INT6-адаптер.** Наши веса — не GGUF Q4_K/Q5_K/Q6_K; у всех кандидатов точка интеграции — функция распаковки
   блока в int8 (для MMA) или в float (для dp4a). Её стоимость входит в бюджет ПСП: scales/zero-points добавляют
   3–6 % байт на блок, это надо учесть в §0 арифметике.
8. **Лицензии.** MIT/BSD-3 — сохранить copyright; Apache-2.0 (vLLM, SGLang, FlashInfer, KTransformers) —
   при переносе кода добавить NOTICE. Все кандидаты в PORT — MIT/Apache-2.0/BSD-3, т.е. совместимы.
9. **Как мерить.** ncu: `dram__bytes_read`, `sm__throughput`, `smsp__inst_executed`, launch count на шаг;
   nsys: таймлайн шага и пузырь PP. A/B: rows = 3/17/33, 3 прогона, медианы, `FLASH_LK_STATS=1`; отдельно
   проверить, что число запусков на шаг упало (для 7.1) и что голова батчится (для 7.3).

## 10. Источники (URL и дата)

**Strata (MIT, main 2026-12-12):**

* Репозиторий: <https://github.com/Niko1221/Strata> (лицензия MIT, GitHub API 2026-12-14).
* `engine/src/kernels/cuda/moe_tc_kq_w64.cuh` (строки 1–20, 94, 792), `s2_expert_grouped.cu`, `i8_expert.cuh`,
  `native_moe.cu`, `dense_i8_tc.cu`, `fused_gdn.cu`, `native_mmvq.cu` (строка 3953, `kIlRowsShared`),
  `qsa_select.cu` (2197, 3274, 3368–3370) — <https://github.com/Niko1221/Strata/tree/main/engine/src/kernels/cuda>.
* `docs/QSAROWS.md` — <https://github.com/Niko1221/Strata/blob/main/docs/QSAROWS.md> (замеры RTX 3060/2080 Ti,
  bit-exact, +3.2 %/+0.1 % E2E).
* `docs/MMVQ_IL_TABLE.md` — таблица `kIlRowsShared` для sm_86, измерена на RTX 3060 + RTX 5070.
* `docs/GDN_CONTRACT.md` — формы GDN (S = 128, HK = 16, HV = 48, conv 4 тапа).
* `docs/bench-results/2026-12-06-standard-rtx-3090-qwen4-ultra/README.md` — 92.3/88.3/86.2 tok/s decode,
  1 873/2 065 tok/s prefill на одной RTX 3090 (E2E, не ядро).
* PR #8725 (закрыт 2026-12-09, в `main` нет): <https://github.com/Niko1221/Strata/pull/8725> — 1.63× MoE, 4.20× GDN,
  2.97× QSA, но **RTX 5090 (sm_120)**; наш разбор — `docs/REF-STRATA-WIDE64.md` §3.3.

**llama.cpp (MIT, master 2026-12-14):**

* `ggml/src/ggml-cuda/mmq-few.cu` (порог few-row, строки ~1580–1665), `mmq-few.cuh`, `mmid.cu`, `mmid.cuh`,
  `moe-weighted-reduction.cu`, `mmq-config-ampere.cuh`, `mmq.cuh` (258), `mmvq.cuh` (`MMVQ_MAX_BATCH_SIZE 8`),
  `mmvq.cu` (`get_mmvq_mmid_max_batch_*`), `gated_delta_net.cu/.cuh`, `gated-delta-net-mma.cu/.cuh`,
  `ssm-conv.cu`, `ssm-scan.cu`, `lightning-indexer.cu`, `norm.cu`, `rope.cu`, `argmax.cu`, `top-k.cu`,
  `set-rows.cu`, `softmax.cu`, `cumsum.cu` — <https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda>.

**ExLlamaV3 (MIT, master 2026-12-13):**

* <https://github.com/turboderp-org/exllamav3> — README (Turing sm_75+);
  `exllamav3/exllamav3_ext/arch.cuh` (sm_80+, SMEM sm_86 = 90 КБ);
  `quant/exl3_kernel_map.cu` (`select_gemm_shape` с 108, ветка CC_AMPERE 119–135); `quant/exl3_gemv*.cu`, `exl3_moe*.cu`,
  `exl3_moe_coop_dp4a.cu`, `coop_autotune.cu`.

**Marlin / Machete:**

* <https://github.com/IST-DASLab/marlin> (Apache-2.0, master 2024-09-04) — README: бенчи на **A10 (sm_86)**, ~3.87×,
  batch 16–32; `marlin/marlin_cuda_kernel.cu`.
* vLLM (Apache-2.0, main 2026-12-13): `csrc/quantization/marlin/*`, `csrc/moe/marlin_moe_wna16/marlin_template.h`,
  `csrc/quantization/machete/machete_mainloop.cuh` (SM90 TMA/WGMMA — SKIP).

**FlashInfer / vLLM / SGLang / FLA / causal-conv1d:**

* FlashInfer (Apache-2.0, main 2026-12-13): README, таблица поддержки — «Ampere SM 8.0, 8.6»;
  <https://github.com/flashinfer-ai/flashinfer>.
* vLLM (Apache-2.0, main 2026-12-13): `vllm/model_executor/layers/fused_moe/experts/triton_moe.py`,
  `.../fused_moe/configs/` (383 JSON, 3090 нет), `csrc/attention/dsa/{topk,fused_mqa_topk}/`;
  <https://github.com/vllm-project/vllm>.
* SGLang (Apache-2.0, main 2026-12-14): `python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py`,
  `gdn_replayssm_verify_cuda.py`; <https://github.com/sgl-project/sglang>.
* FLA (MIT, main 2026-12-14): `fla/ops/gated_delta_rule/*`, `fla/modules/causal_conv1d/*`;
  <https://github.com/fla-org/flash-linear-attention>.
* causal-conv1d (BSD-3-Clause, main 2026-08-20): `csrc/causal_conv1d_update.cu`, `csrc/causal_conv1d_fwd.cu`;
  <https://github.com/Dao-AILab/causal-conv1d>.

**2026-репозитории с `sm86`/`3090` (все — ЗАЯВЛЕНО авторами, README на 2026-12-14):**

* `zongxinqian/strata-ampere` (MIT, 2026-12-07): TP2+EP2 на 2×3080 20 ГБ, +31…+41.5 % decode, 130.9 tok/s loop,
  21/21 SHA256 — <https://github.com/zongxinqian/strata-ampere>.
* `migk153/BasaltFit-Ampere` (MIT, 2026-12-14): FITQ-MMQ INT8 TC, 4K decode +48.4/+92.3 % —
  <https://github.com/migk153/BasaltFit-Ampere>.
* `JakeATX/llamAmpere` (MIT, 2026-12-14): sm_86-ядра MoE gating/grouped down, 141.8 tok/s на 3090 Ti —
  <https://github.com/JakeATX/llamAmpere>.
* `palmfuture/Qwen4-35B-A3B-EXL3-SM86` (Apache-2.0, 2026-12-12): EXL3/QSA/GDN на 2–4×3060, +5.9…+14.2 % —
  <https://github.com/palmfuture/Qwen4-35B-A3B-EXL3-SM86>.
* `ildargiv/basalt-3060-12gb` (MIT, 2026-12-11): Qwen4 на одной 3060, 56–84 tok/s —
  <https://github.com/ildargiv/basalt-3060-12gb>.
* `rwkeyes/Strata_Dirigo` (MIT, 2026-12-11): SK3 LUT HIP-only — <https://github.com/rwkeyes/Strata_Dirigo>.
* `DaveByteAI/nano-cuda-moe` (Apache-2.0, 2026-11-12): tiering VRAM/RAM/NVMe — <https://github.com/DaveByteAI/nano-cuda-moe>.
* `Moissanite-Labs/silikernels` (Apache-2.0, 2026-12-13): bare-metal sm_86 PTX/SASS, «0 spill» —
  <https://github.com/Moissanite-Labs/silikernels> (EVALUATE как справочник по SASS, не как движок).
