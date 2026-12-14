# PRIOR-ART P1 / P2: что уже есть в мире, прежде чем писать код

Срез: 2026-12-14 03:20 CET. Автор: `prior-art-p1p2`. Файл: `docs/PRIOR-ART-P1P2.md` (единственный, который я писал).

**Метки.** `VERIFIED` — я прочитал код, карточку или строку PDF в этой сессии (ссылка/якорь рядом). `INFERRED` —
перенос на наш стенд, мной не измерено. `НЕ ПРОВЕРЕНО` — сознательно вне бюджета, сказано честно.

**Короткий ответ.**

- **P1 — не строить.** Механизм из статьи — `softmax(z/T_d)` для *распределения драфтера* при стохастической
  верификации (`T_t = 1`, rejection sampling). Наш pick — чистый argmax, наш verify — greedy: положительное
  масштабирование логитов сохраняет порядок, значит выбранный токен не меняется вообще (это сказано и в самой
  статье). Плюс их собственный замер для DFlash-драфтера (наше семейство): **+0.10 %** принятой длины, для DSpark **0 %**.
  Хедлайн +10 % — это GPT-OSS-120B + EAGLE-3, т.е. сильно недоуверенный драфтер. Кода у статьи нет.
- **P2 — не строить в предложенном виде.** Код *есть* (форк SGLang + merged-дока SpecForge), и есть чекпойнт
  ровно под нашу цель `Qwen4-35B-A3B` — но их **собственные** числа этого чекпойнта на 14-20 % ниже того
  драфтера (RadixArk DFlash2), который у нас уже стоит, а все числа статьи (+35.64 %) сняты при `T=1`
  target-only sampling, greedy-блока в статье нет. Экономика на нашем шаге тоже отрицательная (ниже арифметика).

---

## P1. Калибровка логитов драфтера (arXiv 2611.33111)

Статья: *Draft Calibration for Speculative Decoding: Accelerating LLM Serving by Matching Draft and Target
Distributions*, Yuxing Liu, Wei Zuo, Walid Krichene, Tong Zhang, Li Zhang (UIUC + Microsoft), v1 24.11.2026,
лицензия статьи CC BY 4.0 — [arxiv.org/abs/2611.33111](https://arxiv.org/abs/2611.33111) `VERIFIED`.

### 1.1 Что именно они делают (формула и место применения)

```
# калибровка распределения драфтера; target НЕ трогают
q_cal = softmax(z / T_d)            # z - логиты драфтера, T_d - скаляр на задачу/модель
T_t = 1 (фиксирован), T_d in {0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2};  T_d = 0 == point mass at draft argmax
# далее - обычный rejection sampling: accept if p(x) >= q(x), иначе reject с вероятностью 1 - p/q
# A = 1 - ||p - q||_1 / 2   -- ожидаемая вероятность приёма одного драфт-токена
```

- Применяется **один раз в forward драфтера**, перед драфтингом: масштаб логитов, softmax, сэмплирование
  драфт-токенов. Никакого влияния на цель, на KV, на форму блока (`VERIFIED`: §5.1, §A.1 «Serving configuration»).
- Протокол эксперимента: «our SpecForge/SGLang serving integration with **independent draft-temperature control**
  and **probability-ratio rejection sampling**», `T_t = 1`, `T_d` из сетки, `T_d = 0` — «point mass at the draft
  argmax» (`VERIFIED`: §A.1, строки 928-948 PDF). То есть верификация **стохастическая**, не greedy.
- Их собственные слова про нашу главную проблему: «lowering the temperature leads to a sharper distribution while
  **keeping the rank of candidates the same**» (`VERIFIED`: §5.1). Для argmax-пика это ровно ноль.
### 1.2 Что нашлось в мире

| repo / файл | лицензия | что делает | greedy-verify использует? | port cost | метка |
|---|---|---|---|---|---|
| [arxiv.org/abs/2611.33111](https://arxiv.org/abs/2611.33111) — **кода нет**: на abs-странице, в HTML-версии и на [huggingface.co/papers/2611.33111](https://huggingface.co/papers/2611.33111) ссылок на репозиторий нет, в тексте только ссылки на SpecForge и HF-драфтеры | CC BY 4.0 (статья) | `q_cal = softmax(z/T_d)`, сетка `T_d`, oracle-анализ, token-adaptive head (у них самих «learned heads generally fail») | **нет**: rejection sampling при `T_t = 1` | «порт» = одна строка, но эффект 0 (см. 1.3) | `VERIFIED` (отсутствие ссылки) |
| [vllm-project/vllm#70780](https://github.com/vllm-project/vllm/issues/70780) — RFC «Support Draft Temperature Calibration for Lossless Speculative Sampling» (jeffllq) | Apache-2.0 (репо) | ровно этот механизм, но как RFC: мотивация начинается с «In speculative decoding under **stochastic sampling (temperature > 0)**...» | **нет** (сам RFC ограничен `T > 0`) | 0, если у нас greedy | `VERIFIED` (заголовок + og:description); тело/статус не прочитал (rate limit) |
| [NYCU-EDgeAi/subspec](https://github.com/NYCU-EDgeAi/subspec) — официальная реализация *Substitute Speculative Decoding* | не прочитал (raw fetch: timeout) | резкость драфтера **для greedy-цели**, но через substitute-модель и переранжирование кандидатов по cumulative-prob, а не через скаляр `T` | да (greedy) | не наш случай: offload-специфика, наш якорь — блочный драфтер | `VERIFIED` (что это за репо), лицензия `НЕ ПРОВЕРЕНО` |
| **наш движок**: `src/flash/flash_kernels.cuh:7191 k_argmax_conf_final` (+ `:7148 k_argmax_conf_local`) — pick = чистый argmax и `p(top-1) = 1 / sum_r S_r exp(M_r - M)`; `src/flash/flash_dfl.cuh:1116-1150` — `FLASH_DFLASH_CAL` (эмпирическая таблица «confidence bin -> вероятность приёма» по 7 позициям драфта, 7x11; `=identity` даёт `q = p`); `FLASH_MTP_CONF` (`docs/advanced.md:174`) — порог по произведению top-1 (`FLASH_MTP_TAU 0.60`) | MIT | уже откалибровано, но **в пространстве вероятности приёма**, а не логитов | да, и это единственная калибровка, которая на greedy влияет | 0 | `VERIFIED` |

### 1.3 Почему у нас это ноль (три независимые причины)

1. **Математика.** Наш драфт-токен = `argmax z` (`k_argmax_conf_final`). `softmax(z/T)` при `T > 0` — монотонное
   преобразование, `argmax` не меняется. При greedy-verify принят токен или нет — решает равенство `argmax p` цели;
   `T_d` в это решение не входит. Ноль не «маленький», а точный.
2. **Протокол.** Все числа статьи — `T_t = 1` + rejection sampling. Единственное упоминание greedy во всей статье (§2.1):
   «target-only sampling ... (reducing to exact matching under greedy decoding)» — и ни одного greedy-блока экспериментов.
3. **Их же замер по семействам** (Table 2, `VERIFIED`): EAGLE-3 `T_d=0.8` -> **+2.05 %**; **DFlash `T_d=0.8` -> +0.10 %**
   (top-1 gap 0.93 п.п.); DSpark `T_d=1.0` -> **0 %**. Хедлайн +10.64 % — это GPT-OSS-120B + EAGLE-3 (3.102 -> 3.432).
   Наш драфтер — DFlash2, т.е. ровно та строка, где эффекта нет.

**Риск, если всё же вкрутить.** Деление логитов до `argmax` в fp32 может перекинуть near-tie — у нас уже есть этот
класс отказа: `FLASH_MTP_CONF` «greedy text can differ at near-ties, because the verify width changes»
(`docs/advanced.md:174`). То есть возможный вред при нулевом выигрыше.

### 1.4 Что берём

1. **Диагностику top-1 gap** (target минус draft по вероятности на позициях, где argmax совпал) как одну цифру в наш
   лог/бенч. Она отвечает на вопрос «недоуверен ли наш драфтер» и понадобится только если когда-нибудь появится
   *сэмплирующий* драфт (сейчас его нет). Стоимость — 20 строк, ноль риска.
2. **Ничего больше.** Наша `FLASH_DFLASH_CAL` уже делает то, что статья предлагает, но в пространстве acceptance
   (`q = P(accept | confidence, position)`), а не логитов — и это правильное пространство для greedy.

### 1.5 Что не берём и почему

1. **`T_d` на логиты перед pick** — точный ноль на greedy (п. 1.3.1) плюс риск near-tie (п. 1.3). Это не «дёшево и
   может помочь», это «дорого нулём».
2. **Token-adaptive calibration head / Dirichlet scaling** — у них самих «learned calibration heads generally fail to
   capture it» и «Dirichlet scaling generally does not exceed temperature scaling»; плюс это обучение, а не порт.
---

## P2. DMTP: MTP даёт T1, DFlash2 дорисовывает блок (arXiv 2611.37561)

Статья: *DMTP: A Better First Token for Block Drafting via MTP*, Yuhao Shen и др. (16 авторов, ZJU/HUST/USTC + Alibaba
Token Hub), v1 27.11, v2 30.11.2026, лицензия «arXiv.org perpetual non-exclusive license» —
[arxiv.org/abs/2611.37561](https://arxiv.org/abs/2611.37561) `VERIFIED`.

### 2.1 Что именно они делают (формула и раскладка)

```
# один раунд DMTP
T1, h_MTP = MTP(A, target_state)                     # один шаг нативной MTP-головы
E(T1) <- E(T1) + W_up W_down RMSNorm(h_MTP)          # rank 256, no SiLU, eps 1e-6, W_up/W_down zero-init
block = [A, T1, MASK x 6]                            # 8 слотов, 7 предложений: 1 от MTP + 6 от DFlash2
drafts = DFlash2(block)                              # scored_query_slots = [1..6]
verify(drafts)                                       # цель решает, как обычно
```

- Residual добавляется **только к эмбеддингу T1**; эмбеддинги `A` и `MASK`, target-context путь и KV-интерфейс не
  меняются (`VERIFIED`: §4.3 + карточка `Piggy12/Qwen4-35B-A3B-dmtp`).
- Формула из карточки: `E(T1) <- E(T1) + W_up W_down RMSNorm(h_MTP)`, «implemented as a rank-256 linear factorization,
  without SiLU» (`VERIFIED`: HF card).
- `config.json` чекпойнта (`VERIFIED`): `block_size 8`, `mask_token_id 248280`, `mask_mode consecutive`,
  `target_layer_ids [0,10,20,30,39]`, `fc_in_features 10240`, `use_hc true / hc_lowrank 256`, `use_mrope true /
  mrope_section [11,11,10]`, `selector_rank 256 / top_k 16`, `mtp_t1_input_slot 1`, `scored_query_slots [1..6]`,
  `mtp_proposal_token_count 1`, `dflash_proposal_token_count 6`, `total_proposal_token_count 8`,
  `mtp_t1_residual_type frozen_t1_lowrank_rmsnorm`, `mtp_t1_residual_eps 1e-06`, HF-префикс весов `mtp_prefix_conditioner.`
- Мотив: строгая left-to-right верификация выбрасывает весь блок, если отвергнут первый кандидат; MTP-голова даёт
  лучший первый токен (и OOD-устойчивость), DFlash — дешёвое продолжение.

### 2.2 Что нашлось в мире (код, чекпойнты, апстрим)

| repo / файл | лицензия | что делает | greedy-verify использует? | port cost | метка |
|---|---|---|---|---|---|
| [Sylvan820/sglang-dmtp](https://github.com/Sylvan820/sglang-dmtp) — форк SGLang; в первом 100k диффа PR видны 15 файлов: `srt/speculative/{dmtp_worker,dmtp_runtime,dmtp_mtp_graph,dmtp_head_conditioner_graph,dmtp_selector_graph, dmtp_combined_validation,dflash2_anchor_window,dflash2_contract,dflash_worker_v2,mtp_first_controller,mtp_anchor_fa3, mtp_hidden_only,mtp_prefix_contract,mtp_append_pack,mtp_conditioner_graph}.py` + `kernels/ops/speculative/reject_sampling.py` (Triton) | Apache-2.0 (форк SGLang, заголовки Apache в файлах) | отдельный runtime: MTP-шаг, residual-кондиционер, DFlash2-блок, combined validation; свои CUDA-графы на MTP / head / selector | путь есть (их `reject_sampling` умеет target-only), но `validate_recipe` требует `page_size 1`, **unquantized weights**, FA3-драфт, `max_running_requests <= 32`; `validate_mtp_target` **падает** на QSA-целях | **не копируется**: 15 файлов чужого runtime; читается как спецификация. Наш аналог — `src/flash/flash_dfl.cuh` + MTP-голова | `VERIFIED` (список файлов, `dmtp_runtime.py`) |
| [sgl-project/sglang#50270](https://github.com/sgl-project/sglang/pull/50270) «[Feat] spec: support DMTP speculative decoding», 17 коммитов | Apache-2.0 | тот же код в апстрим | как выше | **открыт, не мержен** (state=open) | `VERIFIED` |
| [SpecForge/docs/sections/concepts/DMTP.md](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DMTP.md) (+ PR #1189) | Apache-2.0 | **тренировочный** рецепт DMTP, уже в main: схема `e~_T1 = e_T1 + f(e_T1, stopgrad(h_MTP))`, «f is checkpoint-specific»; таблица 27B vs DFlash2 под token-level rejection sampling `T=1` | нет | полезно как второй, независимый разбор механики; там же оговорки «inference performance is still being optimized» и «release-specific serving paths do not establish support in an unmodified SGLang release» | `VERIFIED` |
| [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) (04.12.2026) — **чекпойнт ровно под нашу цель** `Qwen/Qwen4-35B-A3B` | apache-2.0 (тег в карточке; файла LICENSE в репо нет — наш `DRAFTER-ZOO.md:110` это уже отметил) | draft-only, 359M BF16, 5 слоёв, hidden 2048, FFN 512, 16q/2kv, head_dim 256, 4 SWA + 1 full, rank-256 top-16 selector, dual-anchor + rank-256 residual | да по механике, но greedy-числа не опубликованы: карточка даёт одно число на датасет, протокол не указан; их 27B-карточка — rejection sampling `T=1` | наш `src/flash/flash_dfl.cuh`, но см. 2.6.2: несовпадение `TAPL` и `MASKTOK` | `VERIFIED` (карточка + config.json) |
| [Piggy12/Qwen3.6-27B-DMTP](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP), [Piggy12/Qwen3.8-next-120b-dmtp](https://huggingface.co/Piggy12/Qwen3.8-next-120b-dmtp) | apache-2.0 | те же адаптеры для других целей (27B — low-rank residual, 120B — fused normalized T1 embedding) | нет | к нам не применимы | `VERIFIED` |
| **наш драфтер (база сравнения)**: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | apache-2.0 | DFlash2 block 8 (anchor + 7), `target_layer_ids [19,23,27,31,35]`, selector rank 256 / top-16, AL **4.664 greedy / 4.354 при T=1.0** (их карточка, 6 датасетов, 40K контекст) | да (greedy-колонка опубликована) | уже стоит | `VERIFIED` | ### 2.3 Числа и протокол — где подвох для нас

- **Протокол основного 35B-блока — стохастический**: «Our long-context Qwen3.6-35B-A3B benchmark ... use **target-only
  sampling** with a draft block size of K = 7», «all runs use temperature 1.0» (`VERIFIED`: §6.1). Greedy-блока в
  статье нет: слово «greedy» встречается один раз, в §2.1, и только как замечание, что target-only сводится к exact
  matching при greedy.
- **35B-A3B, Table 1(a)** (`VERIFIED`): Code — Native MTP 3.4854, DFlash 3.2159, **DMTP 3.8217**; Agent — 4.1695 /
  4.5266 / 5.0986. То есть на нашей размерности они бьются с **DFlash** и с 4-шаговым MTP: +18.8 % к DFlash и
  **+9.7 % к MTP** по Code. DFlash2 в 35B-блоке не участвует вообще.
- **Откуда +35.64 %**: это «up to» по long-context задачам, и в статье это 27B-блок, где база — DFlash2 (Code
  3.9621 -> 4.6022 = +16.2 %; SWE 2.9273 -> 3.9427 = +34.7 %). Переносить этот «up to» на наш 35B как обещание
  нельзя; `VERIFIED` по Table 1(a)/(b).
- **Первый токен**: 71.00 % -> 81.81 % (Qwen3.6-35B-A3B, `T=1`) — это и есть весь механизм (`VERIFIED`: §1, §6).
- **Оверхед**: +0.403 мс/раунд (+4.5 %) на Code, +0.550 мс (+5.7 %) на SWE при TP4; половина — LM-head по всему
  словарю (0.27-0.29 мс), драфт 0.442 vs 0.427 мс (`VERIFIED`: §A.2, Fig. 5).

**Сверка карточек на одной цели `Qwen4-35B-A3B`** (5 общих датасетов, per-verify AL включая бонус):

| датасет | DMTP-чекпойнт (их карточка) | RadixArk DFlash2, T=1.0 | RadixArk, greedy |
|---|---:|---:|---:|
| GSM8K | 4.615 | 5.535 | 5.800 |
| MATH-500 | 4.342 | 5.017 | 5.385 |
| HumanEval | 3.824 | 4.519 | 4.933 |
| MBPP | 3.876 | 4.521 | 4.817 |
| AIME | 3.627 | 3.982 | 4.329 |
| **среднее по 5** | **4.057** | **4.715** | **5.053** |

То есть **выпущенный DMTP-чекпойнт под нашу модель на ~14 % ниже нашего драфтера при T=1 и на ~20 % ниже при greedy**
(`INFERRED`: харнессы разные — их карточка не указывает точность цели и конкурренсию, RadixArk снимал на NVFP4/40K
через SpecForge; но оба числа — «per-verify AL», и разрыв систематический по всем пяти задачам).

**Наша собственная база** (`docs/DRAFTER-ZOO.md:44-48`): приём DFlash2 94.4 % (edit) / 77.3 % (fresh), MTP `k=6` AL 4.81,
323 / 294 tok/s. И DFlash2 у нас работает **только для одной беседы** (в батчевом PP-шаге AL 1.15 — наш незакрытый баг),
а DMTP по конструкции требует MTP-шага в том же шаге, т.е. наследует это ограничение.

### 2.4 Экономика на нашем стенде (`INFERRED` из `docs/BENCH.md`)

```
# docs/BENCH.md:125-128, наш замер
step_ms = 6.66 + 1.27 * k_mtp + 0.56 * (rows - 1 - k_mtp)   # MTP-черновик 1.27 мс, lookup-строка 0.56 мс
dfl_step_ms = 5.82 .. 9.02                                   # по числу проверяемых драфтов (1 карта)
# DMTP = DFlash2-шаг + один проход MTP-головы (+1.27 мс на нашем стенде)
overhead = 1.27 / 9.02 = +14 %                               # у них: +4.5 % (LM-head 0.28 мс на TP4)
breakeven: dAL >= 14 %                                       # их 35B: +9.7 % к MTP, +18.8 % к DFlash, но не к DFlash2
```

Вывод: чтобы DMTP окупился по tok/s на нашем шаге, нужен прирост принятой длины не меньше 14 % только на
окупаемость, а их лучшее число на нашей размерности — +9.7 % к MTP. Срезать оверхед можно, прогоняя LM-head T1 по
нашему draft-словарю (`QE_MTP_VOCAB 65536` вместо 248k, `docs/advanced.md:647`) — это, `INFERRED`, делит 1.27 мс
примерно на три, но это отдельная работа и отдельный риск. С их выпущенным чекпойнтом (4.06 против наших 4.7/5.05)
знак всё равно отрицательный.

### 2.5 Что берём (max 2)

1. **Формулу и раскладку слотов как спецификацию** — `sglang-dmtp` (Apache-2.0) и merged-дока
   `SpecForge/docs/sections/concepts/DMTP.md`: residual `W_up W_down RMSNorm(h_MTP)` **только** в эмбеддинг T1,
   `[A, T1, MASK x 6]`, `scored_query_slots [1..6]`, rank 256 / eps 1e-6. Наши точки входа: `src/flash/flash_dfl.cuh`
   — `k_set_tok` (519-523: `tok[i] = i == 0 ? anchor : MASKTOK`), `k_emb_block` (524-527: `x[t] = embedding`),
   `dfl_block` (1261). MTP-голова и её hidden у нас уже есть (`k_mtp_prep`, `mtp_pre_*`, `mtp_hn_`).
   Форма блока у нас та же (BLK 8, anchor + 7), т.е. бюджет строк 32 = 4 блока не меняется.
2. **Гейт перед любым кодом — измерить T1-приём** нашей MTP-головы против приёма первого слота DFlash2 на наших
   фикстурах (у них 71.00 % -> 81.81 %). Если у нас MTP-голова не лучше DFlash2 по первому токену, DMTP не даст
   ничего — это их собственный механизм, и проверяется двумя счётчиками в логе, без сборки.

### 2.6 Что не берём и почему (max 2)

1. **Их runtime.** 15 файлов, отдельные CUDA-графы на MTP / head conditioner / selector, требования `page_size 1`,
   **unquantized weights**, FA3-драфт, `max_running_requests <= 32`, `validate_mtp_target` падает на QSA-целях
   (`VERIFIED`: `dmtp_runtime.py`). У нас sm_86, INT6/INT8/INT4, PP2 23/17 — переносить нечего, писать своё;
   это недели, а не «1-2 дня» из плана.
2. **Их чекпойнт как замена нашему драфтеру.** По их же карточке он ниже RadixArk на 14-20 % (таблица 2.3), плюс
   требует перепайки констант: у них `target_layer_ids [0,10,20,30,39]` и `mask_token_id 248280`, у нас
   `TAPL {20,24,28,32,36}` и `MASKTOK 248077` (`src/flash/flash_dfl.cuh:16-17`) — это не «заменить каталог», это
   пересборка под другую геометрию тейпов, новый конвертер (`mtp_prefix_conditioner.*`) и A/B на нашем INT4-формате.
---

## 3. Сводка: что строить

| пункт | код в мире | лицензия | greedy-совместимость | вердикт |
|---|---|---|---|---|
| P1 калибровка логитов | нет (у статьи кода нет; есть RFC vLLM #70780 без кода) | CC BY 4.0 / Apache-2.0 | **несовместимо**: стохастическая верификация, у нас argmax-инвариант | **НЕ СТРОИТЬ** |
| P2 DMTP | есть (форк SGLang + PR #50270 open; SpecForge main merged; чекпойнт под нашу цель) | Apache-2.0 + apache-2.0 чекпойнт | совместимо по механике, но числа сняты при `T=1`, greedy-блока нет | **НЕ СТРОИТЬ сейчас**; сначала гейт T1-приёма (2 счётчика) |

**Если всё-таки P2**: копировать не код, а спеку — читать
`sglang-dmtp/python/sglang/srt/speculative/dmtp_worker.py` и `dmtp_head_conditioner_graph.py`, реализовывать в
`src/flash/flash_dfl.cuh`; конвертер — наш, с новым префиксом весов `mtp_prefix_conditioner.`.

## 4. Чего я не проверил (честно)

- **Тело и статус** vLLM RFC #70780 (GitHub API rate limit 60/ч, reset ~03:35): прочитан только заголовок и og:description.
- **Лицензия SubSpec** (raw.githubusercontent таймаут).
- **Есть ли у P1 авторов незалинкованный код** — проверял только abs/HTML/HF-papers; «ссылки нет» не равно «кода нет».
- **TensorRT-LLM / llama.cpp / ExLlama / Strata** по P1: не грепал (вне бюджета). В SGLang аргументы в этой ревизии
  переехали в `arg_groups/` (`server_args.py` чист, `namespace_of(ServerArgs)`), поэтому мой греп там неубедителен —
  отсутствие ручки «температура логитов драфтера» в апстриме считаю `INFERRED`, а не `VERIFIED`.
- **Свой замер** T1-приёма MTP vs DFlash2 (гейт из 2.5.2) не делал: это работа для `impl-*`, не для prior-art.

## 5. Источники

- [arxiv.org/abs/2611.33111](https://arxiv.org/abs/2611.33111) — Draft Calibration (PDF: §5.1, §A.1, Table 1/2).
- [arxiv.org/abs/2611.37561](https://arxiv.org/abs/2611.37561) — DMTP (PDF: §2.1, §4.3, §6.1, §A.2, Table 1).
- [github.com/Sylvan820/sglang-dmtp](https://github.com/Sylvan820/sglang-dmtp),
  [sgl-project/sglang#50270](https://github.com/sgl-project/sglang/pull/50270),
  [SpecForge DMTP.md](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DMTP.md).
- [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp),
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- [vllm-project/vllm#70780](https://github.com/vllm-project/vllm/issues/70780),
  [NYCU-EDgeAi/subspec](https://github.com/NYCU-EDgeAi/subspec).
- Наши файлы: `src/flash/flash_kernels.cuh:7148,7191`, `src/flash/flash_dfl.cuh:16-17,519-527,1116-1150,1261`,
  `docs/BENCH.md:125-128`, `docs/advanced.md:174,647`, `docs/DRAFTER-ZOO.md:44-48,110`.