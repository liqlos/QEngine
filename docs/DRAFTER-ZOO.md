# DRAFTER-ZOO: какие драфтеры реально поставить на Qwen4-35B-A3B сегодня

Дата документа: 2026-12-14. Автор: агент drafter-zoo (по заданию lead). Только чтение кода и сети:
ничего не собрано, не запущено, docker/GPU-задач не было (запрет). Рабочий каталог /home/aleksei/Projects/homelab/ai/qengine.

Пометки (грепаются):
* **[VERIFIED]** — прочитано в коде движка, в конфиге чекпойнта, в карточке модели или в наших записанных
  замерах; ссылка/строка указана.
* **[INFERRED]** — следствие из прочитанного, не измерено на нашем стенде (или измерено в чужом харнессе,
  что для наших чисел не то же самое).

Формат ссылок: URL + дата публикации/создания (для HF — createdAt карточки, для страниц — дата поста,
для arxiv — дата сабмита). Дата доступа ко всему: 2026-12-14.

## 0. Abstract (EN)

A decision table, not a survey. Our target is Qwen4-35B-A3B INT6 on 2x RTX 3090 (SM86, PP2 23/17, 32 verify
rows ceiling) running our own flash engine, which already carries two drafter paths: a compiled-in DFlash2
block drafter (src/flash/flash_dfl.cuh) and the native MTP head. Verified in this pass: (a) the DFlash2 we run
is RadixArk/Qwen4-35B-A3B-Dflash2 and its geometry matches our compiled constants exactly, so it loads as-is;
(b) a second, long-context fine-tune of the same geometry exists (incoai, 2026-12-08) and is a drop-in swap;
(c) the only drafter trained on agent traffic for our exact target is Piggy12/Qwen4-35B-A3B-dmtp (2026-12-04,
DMTP, Apache-2.0), but its geometry (head_dim 256, one full-attention layer, MRoPE, hyper-connections, an MTP
residual adapter) does not match our compiled path, so it is code work, not a config swap; (d) the official MTP
head was revised once (2026-12-07, "1207") and we already run that revision - the 2026-12-08 re-commit changed
only the README; (e) DSpark, EAGLE-3 and Medusa have no Qwen4 weights at all, and DSpark/EAGLE-3 are 1.9-3.2B
parameter drafters that cannot fit our 24 GB cards next to a 35B target. Licensing: all three candidates worth
loading are Apache-2.0; the blockers sit on DSpark weights (license "other", no LICENSE file) and on
deepseek-ai drafter dumps (no license declared).

## 1. Инвентарь: что уже стоит

| слой | чем является | факты |
|---|---|---|
| цель | Qwen4-35B-A3B | 40 слоёв, hidden 2048, 16 Q / 2 KV x head_dim 256 (Qwen Sparse Attention), 256 экспертов по 8, vocab 248320, 20B n-граммных эмбеддингов, MTP 1 слой / 2B параметров, ctx 1 048 576 [VERIFIED: https://huggingface.co/Qwen/Qwen4-35B-A3B, 2026-12-03; локальный text_config] |
| MTP-голова | mtp.* в официальных шардах (31 ключ в индексе, эксперты упакованы) | у нас распакована в mtp.safetensors: 797 тензоров, 1.72 GB BF16; mtp-int4.safetensors 464 MB; mtime 2026-12-07 18:16 = ревизия "1207" [VERIFIED: локальный каталог модели, https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/model.safetensors.index.json] |
| DFlash2-драфтер | RadixArk/Qwen4-35B-A3B-Dflash2 | 395 158 784 параметра, 81 BF16-тензор, 790.3 MB; block 8, 5 слоёв, hidden 2048, selector rank 256 / top-16, target_layer_ids [19,23,27,31,35] [VERIFIED: карточка, 2026-12-03, lastModified 2026-12-07; вес на стенде /data/dflash2/model.safetensors 753 MB, 81 тензор - docs/WIDE64.md секция 6] |
| lookup/корпус | наш собственный суффиксный драфтер | FLASH_LOOKUP (история слота) + FLASH_CORPUS (кольцо ответов), кольцо на каждой стадии PP, FLASH_CORPUS_SCAN 2 MiB позиций по умолчанию [VERIFIED: docs/advanced.md:107-113] |

Измеренное на этом стенде (2x3090, PP2 23/17, greedy; docs/WIDE64.md:405, docs/DFLASH2-PP-BATCHED.md):

| арм | edit c=1 приём | fresh c=1 приём | tok/s edit / fresh |
|---|---|---|---|
| DFlash2, PP=2 (вне графа) | 94.4 % | 77.3 % | 323.2 / 294.5 |
| MTP, k=6 | 64.2 % (316/492) | - | AL 4.81 |
| DFlash2 в батчевом PP-шаге (наш WIP, FLASH_DFLASH_PP=1) | AL 1.15 | AL 1.15 | 2.5 % (51/2067) |

Последняя строка - не свойство драфтера, а наш незакрытый баг PP-подключения (см. §4.2 и §8, внешние
подтверждения - vLLM PR #71719, merged 2026-12-12; TensorRT-LLM PR #23574, 2026-12-08).

## 2. Что именно может загрузить наш движок

### 2.1. DFlash2 во flash-пути: геометрия вкомпилирована

Загрузчик Qwen4-драфтера - не конфигурируемый: константы в src/flash/flash_dfl.cuh:9-17.

    DH=2048  DNQ=16  DNKV=2  DHD=128  NL=5  NT=5  BLK=8
    WIN=2048 DTOPK=16 RANK=256 GS=16 DINTER=6144
    MASKTOK=248077  RING=WIN+64=2112
    TAPL[5] = {20, 24, 28, 32, 36}

[VERIFIED: src/flash/flash_dfl.cuh:9-17, комментарий :4-10: "5 Qwen3-style layers, hidden 2048, 16 q / 2 kv
heads x 128 with q / k norm, MLP 6144, causal block of 8 rows ... sliding window 2048 ... target layers
20/24/28/32/36 ... top-16 candidates ... rank-256 codebook selector"]. Переменная часть - только число
черновиков на шаг: FLASH_DFLASH_B (<= BLK) и FLASH_DFLASH_ADAPT [:1044-1053]. Вес: INT4 RTN g128 (или INT8
при FLASH_DFLASH_W4=0), драфт-голова INT8, реплика на каждой карте, 0.23 GB/карту [VERIFIED: лог загрузки,
docs/WIDE64.md:185].

Практическое следствие: "грузится как есть" = "shape чекпойнта совпадает с этими константами". Проверка
совпадения - 81 имя и 81 форма, как в §6 WIDE64; для нового чекпойнта это делается за минуту чтением
заголовка safetensors, без GPU.

Второй, отдельный DFlash2-путь есть у 27B (src/dflash.cpp + src/kernels/dflash.cu, kDflHid=5120, 32 q / 8 kv,
taps {5,19,33,47,61}); он к Qwen4 не относится, но именно в нём живёт валидация конфига с внятными ошибками
[VERIFIED: src/kernels/dflash.cuh:9-21, src/dflash.cpp:160-250]. Для Qwen4-пути такой валидации нет - несовпадение
лечится только правкой констант и пересборкой.

### 2.2. MTP-путь

QE_MTP_FILE (по умолчанию model_mtp.safetensors в каталоге модели), QE_INT8_MTP_FT, QE_MTP_W4=1 (INT4 RTN при
загрузке), QE_MTP_VOCAB, QE_MTP_SCALE, QE_MTP_FILE [VERIFIED: docs/advanced.md:634-646; src/engine.cpp:189;
src/model.cpp:1179-1203]. Загрузчик 27B/Flash-Next ждёт плотные имена mtp.fc.weight, mtp.layers.0.*,
mtp.pre_fc_norm_embedding/hidden, mtp.norm.weight; у Qwen4 MTP-слой - MoE (256 экспертов) плюс HC-микшеры
(mtp.hyper_connection_mixer.*, mtp.layers.0.{attn,mlp}_hyper_connection.*), эти тензоры в нашей распаковке есть,
но в load_mtp 27B-пути не читаются - у Qwen4 свой путь; сверять состав при любой смене головы [VERIFIED:
имена в mtp.safetensors; VERIFIED: src/model.cpp:1179-1203 не содержит hyper_connection; INFERRED: наш MTP-путь
Qwen4 считает HC отдельно].

Аппаратный факт для DMTP: движок и так держит скрытое состояние MTP (mtp_h_, mtp_resid_ в src/model.h:734-735)
- ровно тот тензор, который DMTP подмешивает в эмбеддинг T1 [VERIFIED: src/model.h:734; INFERRED: совместимо
по смыслу, выравнивание (после финального RMSNorm, до lm_head) надо сверить с контрактом DMTP, §4.2].

### 2.3. lookup/корпус

Суффиксный драфтер уже в движке, весов не требует: FLASH_LOOKUP, FLASH_CORPUS (MiB), FLASH_CORPUS_SCAN,
FLASH_CORPUS_MIN=12, FLASH_PP_LOOKUP, FLASH_LK_STATS [VERIFIED: docs/advanced.md:107-113]. 20.8 GB
ngram_int8.safetensors в каталоге модели - это 20B n-граммных эмбеддингов цели, не драфтер [VERIFIED:
локальный каталог; README цели, 2026-12-07].

## 3. Дерево решений (главная таблица)

Столбец "загрузчик": AS-IS = грузится нашим текущим бинарником без правок; SMALL = правка констант и/или
десятки строк; MEDIUM = новые ядра/ветка загрузчика; NO = архитектуры нет в движке.

| # | кандидат (ссылка, дата) | параметры / размер | цель | лицензия | ожидаемый приём: копии / свежий код | VRAM | загрузчик |
|---|---|---|---|---|---|---|---|
| A | MTP-голова, официальная ревизия "1207" (https://huggingface.co/Qwen/Qwen4-35B-A3B, 2026-12-07) | 2B, 1.72 GB BF16 / 464 MB INT4 | Qwen4-35B-A3B | apache-2.0 | копии: хорошо (AL 4.81 при k=6, приём 64.2 %); свежий код: средне | 0.46 GB INT4, уже резидентно | AS-IS (уже стоит) |
| B | RadixArk/Qwen4-35B-A3B-Dflash2 (https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2, 2026-12-03) | 395M, 790 MB BF16 | Qwen4-35B-A3B | apache-2.0 | копии: 94.4 %; свежий код: 77.3 % (наш замер) | 0.23 GB/карту INT4 + ring | AS-IS (уже стоит) |
| C | incoai/Qwen4-35B-A3B-DFlash2 (https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2, 2026-12-08) | 395M, 790 MB BF16 (другой sha256) | Qwen4-35B-A3B | apache-2.0 | INFERRED: как B, лучше на длинном контексте (файнтюн на long-context) | 0.23 GB/карту INT4 | AS-IS (замена каталога) |
| D | Piggy12/Qwen4-35B-A3B-dmtp (https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp, 2026-12-04) | 359M, 718 MB BF16 | Qwen4-35B-A3B | apache-2.0 (в карточке; файла LICENSE нет) | их числа: HumanEval 3.82, MBPP 3.88, GSM8K 4.62, макро 3.55 (per-verify AL) | 0.18 GB INT4 + 2 MB residual + MTP-голова | MEDIUM (head_dim 256, 1 full-attn слой, MRoPE, HC, MTP-residual) |
| E | RadixArk/Qwen3.8-27B-DSpark (https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark, 2026-08-14) | 1.86B, 3.71 GB BF16 | Qwen3.8-27B | other (LICENSE в репо нет) | HumanEval 3.85, MBPP 4.06, macro 3.92 | 3.7 GB BF16 / ~0.95 GB INT4 | NO (hidden 5120, VanillaMarkov-голова, Qwen4-весов нет) |
| F | deepseek-ai/dspark_qwen3_8b_block7 (https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7, 2026-06-28) | 4.74 GB BF16 | Qwen3-8B | не объявлена (нет LICENSE) | для 8B-цели, к нам не применимо | 4.7 GB | NO |
| G | lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-...-Nex (https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex, 2025-12-22) | 3.18B (по дашборду) | Qwen3-30B-A3B | mit | AL 5.12 HumanEval, 4.58 LCB, 3.15 GSM8K (их конфиг 8-7-1-8) | ~6.4 GB BF16 | NO (авторегрессивный EAGLE3-путь, дерево верификации) |
| H | jiapingW/Qwen3.5-35B-A3B-Eagle3-Specforge (https://huggingface.co/jiapingW/Qwen3.5-35B-A3B-Eagle3-Specforge, 2026-03-14) | не указан | Qwen3.5-35B-A3B | mit | к цели не относится | - | NO |
| I | AQ-MedAI/Kimi-K2.7-Code-eagle3 (https://huggingface.co/AQ-MedAI/Kimi-K2.7-Code-eagle3, 2026-06-22) | не указан | Kimi-K2.7-Code | mit | код-ориентированный EAGLE3, но чужая цель | - | NO |
| J | Medusa-1/2 (https://github.com/FasterDecoding/Medusa, 2024) | 4 головы x 0.51B = 2.03B | generic | Apache-2.0 (код) | для Qwen3.8/Qwen4 весов не найдено; для 7-8B AL ~2.3 [INFERRED] | ~4 GB BF16 / ~1 GB INT4 | NO (нет весов; своя тренировка) |
| K | DFlash v1: Qwen3-Coder-30B-A3B / Coder-Next (коллекция z-lab, 2026) | ~0.3-0.5B | Qwen3-Coder-* | apache-2.0 (проверено на 27B-чекпойнте z-lab) | кодовый драфтер, но чужая цель и другой block-протокол | 0.2-0.3 GB | NO (нет Qwen4-весов) |
| L | tencent/Qwen3.8-27B-DSpine-b16 (https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16, 2026-11-07) | не указан | Qwen3.8-27B | apache-2.0 | block 16, иная архитектура | - | NO |
| M | RedHatAI/Qwen3.8-27B-speculator.dflash2 (https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2, 2026-11-09) | не указан | Qwen3.8-27B | apache-2.0 | DFlash2 в упаковке speculator | ~0.5-1 GB | NO (чужая цель, hidden 5120) |
| N | nace-ai/Qwen3.8-27B-DFlash2-Kapitsa (https://huggingface.co/nace-ai/Qwen3.8-27B-DFlash2-Kapitsa, 2026-11-09) | как incoai 27B | Qwen3.8-27B | apache-2.0 | block 16, +6-9 % tok/s на M5 Pro | как 27B | NO, но рецепт - наш (см. §6.3) |
| O | lookup/корпус (движок) | 0 параметров | generic | наша | копии: 3.3x tok/s на копирующих фикстурах (наш замер) | 0 (host RAM) | AS-IS (уже стоит) |
| P | свой файнтюн DFlash2 на нашем трафике | 395M | Qwen4-35B-A3B | apache-2.0 (база) | INFERRED: +6-9 % tok/s по рецепту Kapitsa | 0.23 GB как B | AS-IS (формат тот же) |

## 4. Семейства по одному экрану

### 4.1. DFlash2: какие цели и "языки" есть, и есть ли Qwen4-шный, котором мы не используем

Что такое DFlash2: block-diffusion драфтер, предсказывает блок из 8 позиций за один проход, хранит top-16
кандидатов на позицию, а лёгкий selector (rank-256, билинейная пара predecessor/successor) протаскивает
связную траекторию; два two-tap conv вокруг attention и MLP лечат suffix decay [VERIFIED:
https://inco.ai/blog/dflash2/, 2026-08-18; карточка RadixArk 2026-12-03].

Цели DFlash2 по официальному списку: Qwen3.8 (27B, Flash-Next), Qwen3.6 (35B-A3B), GLM-5.3 и GLM-5.3-Flash,
MiniMax M3.1-Flash, Muse-Glimmer-30B, Inkling-2-Mini, Ornith-1.5-122B, Flint [VERIFIED:
https://github.com/z-lab/dflash, README, доступ 2026-12-14]. Коллекция incoai (13 позиций) добавляет
Qwen4-35B-A3B, MiniMax-M3.1-Flash и GGUF-варианты [VERIFIED: https://huggingface.co/api/collections/incoai/dflash-2].
DFlash v1 (предыдущее поколение) покрывает ещё Qwen3.5 (4B/9B/27B/35B-A3B/122B-A10B/397B-A17B), Qwen3 4B/8B,
Qwen3-Coder-Next, Coder-30B-A3B, Gemma 4, MiniMax M2.5/M2.7, Kimi K2.5/K2.6, GPT-OSS 20B/120B,
Llama-3.1-8B, GLM-5.1 [VERIFIED: тот же README].

Языковых вариантов нет: ни в организации RadixArk (31 репозиторий по листингу на 2026-12-14, из них DFlash2 - Qwen4-35B-A3B 2026-12-03,
Kimi-K3.1-Dflash2-Preview 2026-11-04, Kimi-K3.1-Dflash2-Preview-v2 2026-11-21, Minimax-M3.1-Flash-Dflash2
2026-10-22, Muse-Spark-Open-DFlash2 2026-10-13), ни в коллекции incoai нет вариантов "-ru/-zh/-code":
чейкпойнт привязан к токенизатору и скрытым состояниям цели, а не к языку [VERIFIED: перебор
https://huggingface.co/api/models?author=RadixArk (доступ 2026-12-14), коллекция выше].

Есть ли для Qwen4-35B-A3B что-то, чего мы не используем: да, ровно один осмысленный вариант -
incoai/Qwen4-35B-A3B-DFlash2 (2026-12-08), файнтюн RadixArk-чейкпойнта на long-context данных, тот же
dflash_config (block 8, taps [19,23,27,31,35], mask 248077, selector rank 256/top-16), но другой sha256
веса (9b707b7f..., 790 326 328 байт против 50dd263e..., 790 326 352) [VERIFIED: карточка, config.json,
blob-метаданные обеих карточек]. Остальное по Qwen4 - GGUF/MLX/FP4-переупаковки (foobarbif, gufo-org,
SuperLogic, dzannotti, linsonkurian, ponzles, MLXBits, anik-jha) и "SPK1337/...-MTP-DFlash2-NInfer-v3":
для нашего загрузчика это либо не тот формат (GGUF/MLX), либо прошитые сторонним движком пары, а не
BF16-исходник [VERIFIED: выдача https://huggingface.co/api/models?search=dflash2, 2026-12-14].

Отдельно про block size: у RadixArk/incoai block 8 = наш BLK. Kapitsa-вариант для 27B переписан на block 16
(один разговор, 16 токенов за шаг) [VERIFIED: карточка Kapitsa, 2026-11-09]. Для нас block 16 - правка
kDflBlock и ядер; выигрыш на c=1 возможен, но это отдельная работа, не "поставить вечером".

### 4.2. DMTP (Piggy12, Qwen4-35B-A3B)

Идея: нативная MTP-голова даёт первый кандидат T1, её скрытое состояние через rank-256 residual
(W_up W_down RMSNorm(h_MTP), без SiLU) подмешивается в эмбеддинг T1, а DFlash2-драфтер дорисовывает остаток
блока; цель верифицирует всё вместе [VERIFIED: карточка 2026-12-04;
https://arxiv.org/abs/2611.37561, submitted 2026-11-27, v2 2026-11-30; https://docs.sglang.io/SpecForge/.../DMTP.md].

Почему это ровно наша тема: чекпойнт обучен на continual pre-training данных, "primarily covering agent,
vision-language, and long-context tasks", и его можно дотюнить SFT на кодинге [VERIFIED: карточка]. Это
единственный публичный драфтер для Qwen4-35B-A3B, обученный на агентском трафике.

Числа (их харнесс, per-verify accepted length, включая бонус цели): макро 3.5528; GSM8K 4.6154, HumanEval
3.8242, MATH500 4.3418, MBPP 3.8757, AIME 2024 3.6266, Alpaca 2.6194 [VERIFIED: карточка]. Прямо с нашими
94.4/77.3 % это не сравнивается: другой харнесс, другая цель-сборка (у них NVFP4/FP8-цели), другой протокол
[INFERRED].

Что не совпадает с нашим загрузчиком (полный список из config.json, 2026-12-04):

| поле | у нас (flash_dfl.cuh) | у DMTP | следствие |
|---|---|---|---|
| head_dim | 128 | 256 | ядра attention/rope переписать под 256 |
| intermediate_size | 6144 | 512 | приемлемо (кратно 128), меняется только константа |
| layer_types | 5 x sliding 2048 | 4 x sliding + 1 x full_attention | нужен полноценный full-attn слой (KV растёт с контекстом) |
| target_layer_ids | 20,24,28,32,36 (номера слоёв движка; в конфиге RadixArk [19,23,27,31,35], у нас +1) | 0,10,20,30,39 (конфиг DMTP) | другая карта tap-слоёв, другая цена захвата |
| mask_token_id | 248077 | 248280 | константа |
| rope | default, theta 1e7 | MRoPE (mrope_section [11,11,10], interleaved), partial 0.25 | новая rope-ветка |
| прочее | - | use_hc (4 ветки, lowrank 256), attn output gate, zero-centered gamma, clip_mlp_output 1000, sample_from_anchor, mask_mode consecutive | HC-микшер внутри драфтера + MTP-residual адаптер |

[VERIFIED: config.json DMTP; src/flash/flash_dfl.cuh:9-17]. Вердикт: MEDIUM, не вечер. Порядок работы, если
идти: (1) вынести константы в конфиг с валидацией как в 27B-пути; (2) head_dim 256 в rope/attention-ядрах;
(3) 5-й слой как full attention; (4) MRoPE; (5) HC-микшер и residual T1 (2 MB весов); (6) сверка приёма на
32-строчном харнессе. Ожидание по приёму: на свежем коде DMTP-карточка даёт HumanEval 3.82 при DFlash2 4.93
у RadixArk - то есть на общем коде DMTP скорее хуже, и смысл есть только если агентские/длинноконтекстные
сценарии дадут больше, чем потеря [INFERRED].

### 4.3. DSpark

Метод: полуавторегрессивный драфтер (параллельный бэкбон + лёгкий последовательный модуль) плюс
"confidence-scheduled verification" - длина верификации на запрос по оценке выживания префикса; в
DeepSeek-V4-продакшене даёт +60-85 % к скорости пользователя против MTP-1 при том же throughput
[VERIFIED: https://arxiv.org/abs/2607.05147, 2026-07-06].

Веса: RadixArk/Qwen3.8-27B-DSpark - 1 857 358 337 параметров (1.86B), hidden 5120, 5 full-attention слоёв,
VanillaMarkov rank 256, gamma 7, target layers [5,19,33,47,61], лицензия "other" [VERIFIED: карточка,
2026-08-14]. Плюс мелкие: deepseek-ai/dspark_qwen3_{4b,8b,14b}_block7 (2026-06-28, 4.74 GB у 8B, лицензия не
объявлена), openbmb MiniCPM-DSpark, LiquidAI LFM-DSpark, nvidia MiniMax-M3-DSpark [VERIFIED: выдача
https://huggingface.co/api/models?search=dspark, 2026-12-14].

Для нас: Qwen4-весов DSpark нет ни у кого; ближайший - 27B-чейкпойнт с hidden 5120, что не грузится в наш
flash-путь вообще; 1.86B параметров рядом с 35B-целью на 24 GB картах - это ~0.95 GB INT4 в лучшем случае и
почти наверняка вытеснение KV [INFERRED]. Плюс прямое измерение конкурента: в блоге inco "DSpark correction"
даёт +77.8M параметров, +9.6 % латентности цикла и AL 4.494/4.08 против path selection 4.614/4.25 при +2.0M
и +0.6 % [VERIFIED: https://inco.ai/blog/dflash2/, 2026-08-18, Table 2]. То есть та часть DSpark, которую
имело бы смысл копировать, у нас уже реализована иначе и дешевле (value-proportional row budget, +23 %).

Что стоит взять бесплатно: идею confidence-scheduled длины верификации - у нас её роль играет бюджет строк
по сегментам; сверить формулы полезно, веса не нужны.

### 4.4. EAGLE-3

Для Qwen4 весов нет: поиск по HF даёт только Qwen3/Qwen3.5/Qwen3.6-эпоху (AngelSlim/Qwen3-{1.7B,4B,8B,14B}_eagle3
2025-07; Tengyunw/qwen3_30b_moe_eagle3 2025-07-02, MIT; RedHatAI/Qwen3-30B-A3B-Instruct-2507-speculator.eagle3
2025-12-12, apache-2.0; lmsys Qwen3-30B-A3B 2025-12-22; jiapingW/Qwen3.5-35B-A3B-Eagle3-Specforge 2026-03-14, MIT)
[VERIFIED: https://huggingface.co/api/models?search=eagle3+qwen, 2026-12-14]. "qwen4 eagle" в выдаче - это
Qwen-4B, а не Qwen4 [VERIFIED: те же id].

Почему не "вечер": EAGLE3 - авторегрессивный драфтер (1 слой + fc на 3 скрытых слоя + общая lm_head); в src/
нет ни одного упоминания eagle/medusa (grep пуст), дерева верификации в flash-пути тоже нет [VERIFIED: grep по src/, 2026-12-14]; плюс размер: чекпойнт под Qwen3-30B-A3B весит 3.18B параметров
по дашборду SpecBundle [VERIFIED: https://docs.sglang.io/SpecForge/specbundle.html, снапшот 2026-11-16] -
для 35B-A3B это ~6 GB BF16. На 2x24 GB с 20B n-граммными эмбеддингами цели это не вариант [INFERRED].

Полезное наблюдение: кодовые драфтеры в EAGLE3-мире существуют и они чужие по цели -
AQ-MedAI/Kimi-K2.7-Code-eagle3 (2026-06-22, MIT), lmsys SGLang-EAGLE3-Qwen3-Coder-30B-A3B и
Qwen3-Coder-480B-A35B [VERIFIED: коллекция lmsys/specbundle, 2026-11-16]. Это подтверждает: "кодовый драфтер"
всегда привязан к цели, универсального нет.

### 4.5. Medusa

Весов под Qwen3.8/Qwen4 нет: поиск даёт только Qwen2-эпоху и мелкие самоделки (anubhavkamal/medusa-qwen-sft
2026-04-25, siyuehuang/Qwen2-7B-Instruct-medusa 2024-09-26, Bro-AKun/Medusa-Qwen8b 2026-01-14 - единицы
скачиваний) [VERIFIED: https://huggingface.co/api/models?search=medusa+qwen, 2026-12-14]. Цена: Medusa-1 -
это K полнословарных голов, 4 головы x 248320 x 2048 = 2.03B параметров = ~4 GB BF16 (~1 GB в INT4), при этом
приём на 7-8B-моделях исторически AL ~2.3 [INFERRED: из устройства метода, https://github.com/FasterDecoding/Medusa, 2024]. Вывод: не тратить
время, пока не появится Qwen4-совместимый чекпойнт.

### 4.6. Официальная MTP-голова: ревизии, и что мы уже возим

История репозитория Qwen/Qwen4-35B-A3B [VERIFIED:
https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/commits/main, доступ 2026-12-14]:

* 2026-12-03 - init commit, первая версия mtp.*.
* 2026-12-07 12:22 UTC - "Update MTP weights (1207)": изменились шарды model-00031/00032/00033 (сверка LFS
  oid); README: "Update (2026/12/07): The MTP module has been updated to improve generation speed; the main
  model weights remain unchanged" [VERIFIED: README, 2026-12-07; сверка дерева 849378c8d -> e45bb95].
* 2026-12-08 06:25 UTC - второй коммит с тем же названием "Update MTP weights (1207)": шарды те же
  (oid совпадают), изменился только README [VERIFIED: сверка e45bb95 -> c93e56b, diff = README.md].

Мы возим 1207: mtp.safetensors создан 2026-12-07 18:16, то есть после первого 1207-коммита и до
перекоммита 12-08 [VERIFIED: локальный mtime; INFERRED: содержимое равно 1207-ревизии]. Новее официальной
головы нет; перекачивать нечего.

Риск, который стоит закрыть чтением (не сегодня): наш 27B-загрузчик MTP игнорирует
mtp.hyper_connection_mixer.* и *_hyper_connection.* - если Qwen4-путь делает то же, приём MTP занижен
относительно возможного [INFERRED: имена в чекпойнте; отсутствие этих имён в src/model.cpp:1179-1203].

### 4.7. n-gram/suffix-only

Своё уже есть и работает: lookup по истории слота и по кольцу корпуса, FLASH_CORPUS_SCAN ограничивает
скан, FLASH_CORPUS_MIN=12 отсекает короткие совпадения [VERIFIED: docs/advanced.md:107-113]; на копирующих
фикстурах - 3.3x tok/s (наш замер, брифинг lead). Внешние пакеты смотреть смысла мало: prompt-lookup/ngram-
пропозеры живут внутри vLLM/SGLang (vLLM 0.28+ умеет DFlash/ngram в сервере, но это чужой сервер и docker
запрещён), а отдельного "suffix-only драфтера" как чекпойнта не существует по определению [INFERRED].
Единственное, что стоит проверить на нашем стенде, - политика выбора между lookup и DFlash2/MTP на шаг
(у нас уже есть переключение по измеренным tokens/ms, docs/advanced.md:584).

### 4.8. Что ещё вышло в 2026 и не было у нас в поле зрения

* DMTP - 2026-11-27 (arxiv), чекпойнты Qwen3.6-27B, Qwen3.8-Next-120B, Qwen4-35B-A3B (2026-12-04), в
  SpecBundle [VERIFIED: arxiv 2611.37561; https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp; коллекция
  lmsys/specbundle].
* DSpine (Tencent) - 2026-10, block 16, "adjacent causal injection through depth"; чекпойнты
  tencent/Qwen3.8-27B-DSpine-b16 (2026-11-07), Qwen3-8B-DSpine-b16 (2026-10-16) [VERIFIED:
  https://github.com/sgl-project/SpecForge, news 2026-10; https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16].
* Domino - DFlash + GRU-коррекция логитов, Qwen3/Qwen3.6-27B (Huang2020/qwen3.6-27B-domino, 2026-07-06),
  naver-ai DLoop-Domino (2026-10-27) [VERIFIED: SpecForge README news 2026-06; HF].
* Kapitsa - 2026-11-09, рецепт "один эпох файнтюна DFlash2 на 18k собственных ответов при T=0, block 16",
  +6-9 % tok/s на M5 Pro [VERIFIED: карточка].
* RedHatAI "speculator.*" - упаковка драфтеров (Qwen3.8-27B .dflash2 2026-11-09 и .dspark 2026-09-16,
  Qwen3.6-35B-A3B .dspark 2026-07-19), apache-2.0 [VERIFIED: HF].
* SpecBundle (LMSYS/SGLang) - 32 драфтера, EAGLE3/DFlash/DMTP/DSpark/Domino, снапшот 2026-11-16, MIT-код
  тренера [VERIFIED: https://docs.sglang.io/SpecForge/specbundle.html].
* Официальные драфтеры от вендоров моделей: Meta (Muse Glimmer), Poolside (Laguna), Xiaomi (MiMo-V2.5-Pro),
  NVIDIA (Nemotron 3.5 Lightning), plus NVIDIA/Red Hat/Modal публикации DFlash [VERIFIED: inco-блог,
  2026-08-18]. Все - под свои цели.

## 5. Драфтеры, обученные на агентском/кодовом трафике

Что реально существует (и почему нам подходит только один):

| драфтер | на чём обучен | цель | нам |
|---|---|---|---|
| Piggy12/Qwen4-35B-A3B-dmtp (2026-12-04) | CPT: agent + vision-language + long-context; возможен SFT на кодинге | Qwen4-35B-A3B | единственный "под нашу цель и агентский трафик"; MEDIUM-работа |
| AQ-MedAI/Kimi-K2.7-Code-eagle3 (2026-06-22) | код-эндпоинт Kimi | Kimi-K2.7-Code | нет (чужая цель) |
| DFlash v1 Coder-30B-A3B / Coder-Next (2026) | кодовые модели Qwen3 | Qwen3-Coder-* | нет (чужая цель) |
| lmsys EAGLE3-Qwen3-Coder-30B-A3B (2025-12-22) | код | Qwen3-Coder-30B-A3B | нет |
| Poolside Laguna-S-2.1-DFlash (2026-07-11) | кодовая модель Poolside | Laguna | нет |
| свой файнтюн RadixArk-драфтера (рецепт Kapitsa) | наши ответы при T=0, агентские трассы | Qwen4-35B-A3B | да, AS-IS по формату |

Вывод: универсального "агентского драфтера" не продают. Единственные два пути получить драфтер под наш
трафик - взять DMTP (обучен на агентском CPT, но чужая геометрия) или дотюнить свой DFlash2 на собственных
ответах (формат тот же, движок не меняется) [VERIFIED/INFERRED: карточки выше; рецепт Kapitsa].

## 6. Кого грузить следующими

Порядок - по отношению "выигрыш / работа", с учётом того, что вечер у нас один.

### 6.1. Сегодня, замена каталога: incoai/Qwen4-35B-A3B-DFlash2 (2026-12-08)

* Почему: та же геометрия (block 8, hidden 2048, 16/2 x 128, MLP 6144, taps [19,23,27,31,35], mask 248077,
  selector rank 256/top-16) - значит наш бинарник её примет без правок; веса другие (длинноконтекстный
  файнтюн RadixArk-чейкпойнта), лицензия apache-2.0 [VERIFIED: config.json, sha256, карточка].
* Работа: положить model.safetensors в <model>/dflash2/ (или указать FLASH_DFLASH_MODEL) и прогнать
  A/B на 32-строчном харнессе, отдельно длинный контекст (у нас прод 840K).
* Ожидание: на коротком коде - в пределах шума от RadixArk, на длинном контексте - не хуже; если хуже,
  откат в один cp [INFERRED].
* Риск: расхождение логитов на near-tie (наш известный эффект, ROW32-*), поэтому A/B только по приёму и
  тексту на фикстурах, не по tok/s.

### 6.2. Следующий проект (дни, не вечер): Piggy12/Qwen4-35B-A3B-dmtp (2026-12-04)

* Почему: единственный публичный драфтер под нашу цель, обученный на агентском CPT; 359M параметров,
  718 MB BF16, apache-2.0; MTP-голова у нас уже есть и её скрытое состояние движок и так считает
  [VERIFIED: карточка; src/model.h:734].
* Работа: список из §4.2 (head_dim 256, full-attn слой, MRoPE, HC, MTP-residual, taps {0,10,20,30,39}).
  Начинать с выноса констант в конфиг с валидацией - иначе каждая примерка = пересборка.
* Ожидание: на общем коде их AL 3.82 (HumanEval) против 4.93 у RadixArk - то есть грузить имеет смысл
  только под агентские/длинные сценарии, и сначала надо померить именно их [INFERRED].
* Риск: их публичный рантайм сами авторы называют недовалидированным ("End-to-end GPU validation ... remains
  in progress"), а наш PP-путь для драфтера ещё не закрыт (2.5 % приёма) - сначала PP, потом DMTP.

### 6.3. Дешёвый и наш: файнтюн RadixArk-драфтера на собственном трафике (рецепт Kapitsa)

* Почему: ноль работы по движку (формат чекпойнта тот же), ноль лицензионных вопросов (база apache-2.0),
  и это единственный способ получить драфтер, обученный именно на наших правках/копированиях.
* Как у них: 18 000 ответов при T=0, одна эпоха, block 16; +6-9 % tok/s, tokens/check 5.36 против 5.04
  [VERIFIED: карточка Kapitsa, 2026-11-09]. У нас block 8 без правок ядер, поэтому ожидание скромнее -
  но это тот же DFlash2-объектив, а не новая архитектура [INFERRED].
* Что нужно: датасет наших ответов (у нас уже есть кольцо корпуса и replies.txt в бенчах), тренер
  SpecForge (MIT, DFlash2 online-тренинг с 2026-08) или z-lab/dflash, отдельная карта на тренировку
  (у нас её нет - значит это ночная/фоновая задача, а не "сегодня").

### 6.4. Тот, что уже стоит: RadixArk/Qwen4-35B-A3B-Dflash2 (2026-12-03)

Работает, приём 94.4 % на копирующих правках и 77.3 % на свежем коде при c=1; 0.23 GB/карту; в PP-батче
пока сломан наш собственный plug-in (2.5 % приёма) - это баг движка, не чекпойнта. Пока он не закрыт,
продовый драфтер фактически MTP-голова (1207), а DFlash2 живёт в одиночном режиме.

Напоминание: самый большой выигрыш вечера - не новый чекпойнт, а закрытие PP-подключения DFlash2
(внешние подтверждения класса ошибки: vLLM #71719 merged 2026-12-12 - под PP последняя стадия молча едет
на своём embed и почти все черновики отвергаются; TensorRT-LLM #23574 2026-12-08 - состояния Mamba/GDN
под PP перезаписываются до прихода accept) [VERIFIED: docs/FRONTIER-SCAN.md:31,37].

## 7. Лицензии

* Все три пункта §6.1-6.3 - Apache-2.0 (у DMTP лицензия объявлена в карточке, файла LICENSE в репозитории
  нет - для перепубликации цитировать карточку) [VERIFIED: cardData обеих HF-карточек].
* База (Qwen4-35B-A3B) - apache-2.0, значит производные драфтеры можно [VERIFIED: карточка цели].
* Блокеры, которые надо знать: DSpark-веса RadixArk - license "other" и LICENSE-файла в репозитории нет
  (3.71 GB model.safetensors, README, config, dflash.py, dspark.py - и всё) [VERIFIED: tree/main];
  deepseek-ai/dspark_qwen3_8b_block7 и eagle3_qwen3_8b_ttt7 - лицензия не объявлена вовсе (cardData license
  null, LICENSE в репо нет) [VERIFIED: HF API]. Такие веса нельзя тащить в продукт без письменного разрешения.
* Muse Model License (RadixArk/Muse-Spark-Open-*) и прочие вендорские - не наши цели, но в зоопарке они есть;
  не путать с драфтерами под Qwen.

## 8. Источники (URL + дата)

| # | URL | дата | что берём |
|---|---|---|---|
| 1 | https://huggingface.co/Qwen/Qwen4-35B-A3B | 2026-12-03 (обновл. 2026-12-07/08) | цель, MTP 1 слой/2B, 20B n-грамм, ctx 1M |
| 2 | https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/commits/main | доступ 2026-12-14 | две ревизии MTP ("1207"), даты |
| 3 | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 2026-12-03 | наши веса DFlash2, AL-таблица, apache-2.0 |
| 4 | https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2 | 2026-12-08 | long-context файнтюн, тот же config |
| 5 | https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp | 2026-12-04 | DMTP под Qwen4, agent-CPT, AL-числа |
| 6 | https://arxiv.org/abs/2611.37561 | 2026-11-27 (v2 2026-11-30) | метод DMTP, +35.6 % AL к DFlash2 на длинном контексте |
| 7 | https://arxiv.org/abs/2607.05147 | 2026-07-06 | DSpark, confidence-scheduled verification |
| 8 | https://arxiv.org/abs/2602.06036 | 2026-02 | DFlash (база метода) |
| 9 | https://inco.ai/blog/dflash2/ | 2026-08-18 | DFlash2: selector, Table 2 (DSpark correction vs path selection) |
| 10 | https://github.com/z-lab/dflash | доступ 2026-12-14 | список целей DFlash2/DFlash v1 |
| 11 | https://huggingface.co/api/collections/incoai/dflash-2 | доступ 2026-12-14 | 13 чекпойнтов DFlash2 |
| 12 | https://github.com/sgl-project/SpecForge | доступ 2026-12-14 | методы EAGLE3/DFlash/DFlash2/DMTP/DSpark/DSpine/Domino, MIT |
| 13 | https://docs.sglang.io/SpecForge/specbundle.html | снапшот 2026-11-16 | 32 драфтера, размеры, AL по бенчам |
| 14 | https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark | 2026-08-14 | 1.86B, hidden 5120, license other |
| 15 | https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7 | 2026-06-28 | 4.74 GB, лицензия не объявлена |
| 16 | https://huggingface.co/nace-ai/Qwen3.8-27B-DFlash2-Kapitsa | 2026-11-09 | рецепт файнтюна, block 16 |
| 17 | https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16 | 2026-11-07 | DSpine, block 16 |
| 18 | https://huggingface.co/Huang2020/qwen3.6-27B-domino | 2026-07-06 | Domino |
| 19 | https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2 | 2026-11-09 | упаковка speculator |
| 20 | https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex | 2025-12-22 | EAGLE3-пример для A3B-класса |
| 21 | https://huggingface.co/AQ-MedAI/Kimi-K2.7-Code-eagle3 | 2026-06-22 | кодовый EAGLE3, чужая цель |
| 22 | https://github.com/FasterDecoding/Medusa | 2024 | Medusa-1/2 |
| 23 | https://huggingface.co/api/models?author=RadixArk | доступ 2026-12-14 | все DFlash2/DFlash-цели RadixArk |
| 24 | https://huggingface.co/api/models?search=dflash2 (dflash, dspark, dmtp, dspine) | доступ 2026-12-14 | перепись зоопарка |
| 25 | docs/WIDE64.md:163-190, 405 | 2026-12-13 | наши замеры DFlash2 (94.4/77.3 %, 323.2/294.5 tok/s, 0.23 GB/карту) |
| 26 | docs/DFLASH2-PP-BATCHED.md:407, 566, 683 | 2026-12-13 | PP-баг: AL 1.15 / приём 2.5 % |
| 27 | docs/FRONTIER-SCAN.md:31, 37 | 2026-12-14 | vLLM #71719 (merged 2026-12-12), TensorRT-LLM #23574 (2026-12-08) |
| 28 | docs/advanced.md:107-113, 584, 634-646, 654 | 2026-12-13 | FLASH_LOOKUP/CORPUS, QE_MTP_*, QE_DF_* |
| 29 | src/flash/flash_dfl.cuh:4-17, 1044-1053 | 2026-12-14 | константы DFlash2-пути Qwen4 |
| 30 | src/dflash.cpp:160-250; src/kernels/dflash.cuh:9-21 | 2026-12-14 | валидация конфига 27B-пути |
| 31 | src/model.cpp:1179-1203; src/engine.cpp:189; src/model.h:734 | 2026-12-14 | загрузчик MTP, скрытое состояние MTP |

## 9. Реестр утверждений

[VERIFIED] Геометрия Qwen4-DFlash2 совпадает с вкомпилированными константами (flash_dfl.cuh:9-17 против
config.json RadixArk/incoai) - поэтому RadixArk и incoai грузятся без правок; DMTP - нет.

[VERIFIED] Официальная MTP-голова имеет две ревизии по существу (2026-12-03 и "1207" 2026-12-07); коммит
2026-12-08 поменял только README; мы возим 1207.

[VERIFIED] Qwen4-весов DSpark/EAGLE-3/Medusa/DSpine/Domino не существует; все найденные чекпойнты привязаны
к другим целям.

[VERIFIED] Лицензии трёх рекомендаций - Apache-2.0; блокеры - DSpark ("other", нет LICENSE) и
deepseek-ai-драфтеры (лицензия не объявлена).

[INFERRED] incoai-файнтюн не хуже RadixArk на коротком коде и лучше на длинном контексте (публичных AL у
карточки нет, заявлен только файнтюн на long-context).

[INFERRED] DMTP на нашем трафике может выиграть за счёт agent-CPT, но на общем коде его числа ниже
RadixArk-драфтера; сначала PP-фикс и замер на агентских трассах.

[INFERRED] Файнтюн на наших ответах по рецепту Kapitsa даст единицы процентов tok/s, а не десятки;
окупается только потому, что не требует правок движка.
