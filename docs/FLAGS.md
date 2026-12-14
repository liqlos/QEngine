# FLAGS — реестр переключателей движка

`src/` читает **1608** разных переменных окружения в **2230** местах (`bench/w64/flags.py`; срез 2026-12-14,
дерево правят параллельно, поэтому числа плывут на единицы). Здесь — **80** из них: те, что меняют
измеряемое поведение на этом стенде, и те, что уже подвели. Полный список — не этот файл, а парсер;
этот файл отвечает на три вопроса по каждому флагу: что он меняет, чем это измерено и можно ли его
включать.

Числа — только из `bench/w64/results/*.json` и `docs/` (в колонке «Замер» — документ и §). «NOT TESTED»
означает, что прогона не было, и это сказано прямо, а не выведено из кода. Колонка «Статус»:
`default-on` — включён кодом, `default-off` — выключен, `experimental` — включать только армом,
`do-not-use` — измерен и проиграл либо мёртв. Статуса `dead` в таблицах нет: `--dead` находит 0 доказуемо
мёртвых чтений, а флаги, мёртвые по достижимости, помечены `do-not-use`.

## 0. Как пересчитать

```bash
python3 bench/w64/flags.py --filter FLASH_ --filter QE_ --md   # имя, file:line, дефолт, тип, где упомянут
python3 bench/w64/flags.py --undocumented --filter FLASH_      # флаги без единого упоминания
python3 bench/w64/flags.py --dead                              # доказуемо мёртвые чтения (сегодня 0)
python3 bench/w64/flags.py --roots src,server --filter QE_     # плюс серверные os.environ
```

Колонка `docs` парсера: `doc` (docs/ вне archive), `arch` (только docs/archive), `bench` (bench/), `-` —
нигде. Сортировка — имя, файл, строка: одинаковое дерево даёт одинаковую таблицу, без окружения и времени.
Парсер знает `env_int/env_bool/env_float/env_str/env_u64/env_double/env_ll/env_set/getenv` и **не** видит
двух случаев, поэтому реестр курируется руками: имя, переданное в helper строкой (`comm_select_path(... ,
"FLASH_COMM", ...)`, `QE_COMM`, `QE_DECODE_COMM`), и серверные `os.environ` из `server/*.py`.

Отбор: вывод `--filter FLASH_ --filter QE_` пересечён с восемью ключевыми доками (`W64`, `BENCH`,
`PREFILL-SCHED`, `DFLASH2-PP-BATCHED`, `REPORT-FOCUSED`, `REVIEW-W64-ROUND2`, `REVIEW-DFLASH2-PP`,
`PLAN-STATUS`) — 62 имени; в таблицы попали те, у которых есть арм или явный вердикт, плюс флаги,
которые обязан знать оператор (деньги, VRAM, host RAM).

## (a) Параллелизм и стадии

| Флаг | Дефолт | Что меняет | Замер / основание | Статус |
|---|---|---|---|---|
| `FLASH_PAR` | auto | Режим: `auto`/`tp`/`pp`/`pp_prefill` (D3). `pp` — конвейер стадий, prefill и decode идут по слоям через границу карт | PP2 23/17 — базовая линия всех армов; TP2 платит 7.64 и 11.54 мс/шаг на коллективах (`cmp_tp`); `pp_prefill` NOT TESTED | default-on |
| `FLASH_PP_LAYERS` | auto (стенд: 23,17) | Сплит слоёв по стадиям | 20/20 против 23/17 — меньше 0.5 % на 3-строчном шаге (`l2_off` 9.38 мс, `pp20_mtp` 9.41–9.45); 26/14 NOT TESTED | default-on |
| `FLASH_PP_TP` | min(карт, 3) | PP×TP: сколько карт в тензорной группе стадии | NOT TESTED: на 4 картах без проверки peer движок отказывает (`pp_plan.h`) | experimental |
| `FLASH_PP_MAP` | 0 (auto) | Явная карта стадий по GPU (`0,1,2,3`), в том числе группы PP×TP | NOT TESTED | experimental |
| `FLASH_MAX_SEQS` | auto (пустое значение → 16) | Число мест; 0 — подбор по свободной VRAM | 4 места на стенде; 4 — жёсткая крышка одновременности, park при 4 не включается (REPORT-FOCUSED §5 п.14) | default-on |
| `FLASH_SMALL_VRAM` | 1 | Одна копия весов на карту в small-режиме (карта меньше 14 GiB) | ветка для 8–12 GiB карт, на 24 ГБ не включается — NOT TESTED | default-on |
| `FLASH_PPB_GROUPS` | 2 (`N`) | Сколько групп строк несёт один запуск ступенчатого декода | `FLASH_PPB_EVROWS` работает только при > 1 (`flash_pp.cpp:1004`); 4 слота × 2 группы = 64 строки | default-on |
| `FLASH_PPB_MB_MIN` | 4096 | Минимум строк микро-батча prefill (cost model планировщика) | пасс стоит ~0.55 с независимо от числа строк (`flash_capi.cpp:4093-4109`) | default-on |
| `FLASH_PPB_MB_BUSY` | 2048 | Потолок строк пасса, когда декодирует другой слот | 30K промпт = 15 пассов ≈ 8–9 с (PREFILL-SCHED §1.3–1.4) | default-on |
| `FLASH_PFB_BIG` | auto (16384 на медленном линке) | Буфер пасса prefill | 16384 строк = 2 пасса на 30K вместо 15, оценка ~2.2 с (PREFILL-SCHED §1.4) | default-on |
| `FLASH_PPB_DSHARE` | 0.5 (0 при `FLASH_PF_ROUND`) | Окно дека после prefill-вызова, доля окна пасса | стойло декодера = один микро-батч (PREFILL-SCHED §1.3) | default-on |
| `FLASH_PP_HOP16` | 0 | 16 КиБ на строку границы PP вместо 32 КиБ | граница 32 КиБ = 10.2 µs на x4-ноге (BENCH §6); выигрыш от HOP16 NOT TESTED | experimental |
| `FLASH_PP_ROWSLIVE` | 0 | Держит строки `svt_` прошлого шага живыми | хвост режет приём, а не текст (W64 §7 п.4) | experimental |
| `FLASH_PP_SPECPIN` | 0 | Pinned staging для `spec_state_set` | NOT TESTED | experimental |
| `FLASH_COMM` | auto | Путь межкарточного обмена (`ce`/`host`/`p2p`) и порог tax | CE 3.3 и 2.9 ГБ/с, SM-store tax 114.77 → движок берёт copy engine (BENCH §6) | default-on |
| `FLASH_CP_HOST` | 0 (Windows 1) | D3 через pinned host, когда peer access нет | NOT TESTED на стенде | default-off |
| `FLASH_PF_ROUND` | 0 | Prefill пассами: вызов возвращается на границе пасса, после него — R раундов декода | E3 не прогнан; цель — 32K prefill ≤ 2.5 с против 4.4–5.5 с сегодня (PREFILL-SCHED §4.3) | experimental |
| `FLASH_PF_PASS_ROWS` | 16384 | Строк в пассе при `FLASH_PF_ROUND` | равен буферу пасса движка (PREFILL-SCHED §2.2) | experimental |
| `FLASH_PF_PASS_WAIT_MS` | 4000 | Верхняя граница ожидания пасса внутри prefill-вызова | NOT TESTED | experimental |

## (b) Спекулятивное декодирование и корпус lookup

| Флаг | Дефолт | Что меняет | Замер / основание | Статус |
|---|---|---|---|---|
| `FLASH_MTP_K` | 3 | Длина MTP-цепочки; `--mtp-k` выше этого клипается | MTP-черновик 1.27 мс против lookup-строки 0.56 мс (BENCH §4) | default-on |
| `FLASH_MTP_CONF` | 0 | Confidence-биты MTP-цепи | в PP мёртв по построению: `conf_on_ = env_int(...) && !p_.pp()` (flash.cu:3290), точка «815.2» — шум (MASTER §2) | do-not-use |
| `FLASH_DFLASH` | 1 (auto) | DFlash2 как драфтер Qwen4 (решение 2026-12-05); 0 — MTP | в PP DFlash2 медленнее MTP: 321.9/294.9 против 376.8/351.7 tok/s (W64 §1) | default-on (кроме PP) |
| `FLASH_DFLASH_PP` | 0 | DFlash2 на последней стадии PP: 1 — без графа, 2 — в графе, 3 — со сбросом | 2 работает (приём 94.4 и 77.3 %), но −14…−16 %; 1 даёт 0.3 % на `fresh`, 3 — 31 % (W64 §1, §7 п.3) | do-not-use |
| `FLASH_DFLASH_ADAPT` | 1 | Адаптивная длина блока драфтера | в PP мёртв: `dfl_block(em = nullptr)`, длина всегда min(m-1, 7) (REVIEW-DFLASH2-PP:189) | do-not-use |
| `FLASH_DFLASH_B` | 6 | Блок драфтов DFlash2 | тот же путь, в батчевом PP не вызывается (REVIEW-DFLASH2-PP:189) | do-not-use |
| `FLASH_PP_LOOKUP` | 0 | Lookup-драфты в ступенчатом декоде PP (корпус и история) | 1028/1069/1106 против 318/318/330 tok/s (c=1), c4 721/718/822 против 415/418/448 (W64 §1) | default-off (в армах =1) |
| `FLASH_BATCH_LOOKUP` | 1 | Lookup в батчевых шагах; гейт для `FLASH_PP_LOOKUP` | все lookup-армы ходят через него | default-on |
| `FLASH_CORPUS` | 0 | Байт кольца корпуса ответов | 32 МиБ в базовой линии; 128 МиБ при lookup off не меняет ни одного токена (`d_ring` 4/4, BENCH §5) | default-off |
| `FLASH_CORPUS_MIN` | 12 | Минимальная длина матча, попадающего в кольцо | 8 в лестничных армах (REPORT-FOCUSED §2.3) | default-on |
| `FLASH_CORPUS_SCAN` | 2 МиБ (`1<<21`) | Окно сканирования корпуса | 8 МиБ (`SCAN=8388608`) в базовой линии (REPORT-FOCUSED §2.3) | default-on |
| `FLASH_BLK_HI` | 12 в сборке QE_Q35, 0 иначе | Порог длины матча, после которого сегмент получает широкий шаг | 1 карта Qwen4: hi 12 / lmax 8 = 660.6 против 507.8 off, lmax 16 = 614.4 (flash_seq.cu:341-348) | default-on |
| `FLASH_BLK_Q` | 4 | Кратность числа драфтов: меньше форм графов, меньше кэша графов | 1 в лестничных армах, чтобы ширина была точной (REPORT-FOCUSED §2.3) | default-on |
| `FLASH_BLK_L0` | 0 | Разгон первого длинного шага прогона | NOT TESTED | experimental |
| `FLASH_NGRAM_PIN` | 0 | Пин n-грам таблицы в host RAM | таблица 20.80 ГБ pinned, общая для чекпойнтов (REPORT-FOCUSED §1.2) | default-off |
| `FLASH_LK_AIMD` | 0 | AIMD-ширина по доле приёма | 463/567 против 674/792 у фикс. W16 (W64 §1); арм вырождался в фиксированную ширину (REPORT-FOCUSED §5 п.9) | do-not-use |
| `FLASH_LK_EMA` | 0 | Ширина по EMA принятой длины | тот же проигранный класс: 463/567 против 674/792 (W64 §1) | do-not-use |
| `FLASH_LK_COST` | 0 | Cost-gate: ширина по принятым токенам на миллисекунду | тот же класс; на TP-пути мёртв — `q.blk_acc` там не выставляется (REVIEW-W64-ROUND2 §4) | do-not-use |
| `FLASH_LK_WDEF` = 16, `FLASH_LK_WMIN` = 8, `FLASH_LK_WMIN2` = 16, `FLASH_LK_WMAX` = 48 | там же | Окна AIMD/EMA: старт, низ, низ для EMA, верх | живут только при `FLASH_LK_AIMD=1` или `FLASH_LK_EMA=1`; оба 0 и отвергнуты — инертные | do-not-use |
| `QE_CORPUS_FILE` | не задан (в армах `/corpus/replies.txt`) | Файл кольца корпуса (сервер, не `src/`) | за прогон не пишется: `docker rm -f` = SIGKILL, кольцо только в памяти (BENCH §7) | default-on |

## (c) Широкий шаг и его потолки

| Флаг | Дефолт | Что меняет | Замер / основание | Статус |
|---|---|---|---|---|
| `FLASH_BLK_LMAX` | 8 (сборка QE_Q35) / 16 | Ширина широкого шага: строк = `LMAX + 1` | 31 (32 строки) — рабочая ширина: 1028/1069/1106 против 318/318/330; 45 строк чисты, но не быстрее 32; 47 — 2/4, 48 и 49 — 0/4, 63 — 0/8 (W64 §1, §3) | default-on (в армах =31) |
| `FLASH_MOE_DN_FX` | 0 (авто, если `FLASH_ATTN_CHUNK=1`) | Точные fixed-point суммы MoE-down, бит-инвариантность | +4.5 %/запуск при c=8 (smem 32→64 КиБ, 3→1 блок/SM); 49 строк 0/4 → 2/4 (W64 §6) | default-off |
| `FLASH_ATTN_CHUNK` | 0 | Chunked key-split декод-attention | +2.6 % мс/шаг (n=8) и −8.6 % tok/s (c=8); решение 2026-11-06: off, on только в md5-гейтах (flash.cu:490) | default-off |
| `FLASH_BATCH_INVARIANT` | 0 | Логиты строки не зависят от m; 11 настроек ниже — его отказы | −5.6 %: 993.8 → 938.2 tok/s на 32 строках; 49 строк — 2/4 (W64 §6) | experimental |
| `FLASH_PPB_EVROWS` | 1 | Бюджет строк по ценности (водопад по ожидаемым принятым) вместо равной доли | +22.6 % агрегата: 945.3 против 770.9, n=3, CI [942.9, 947.7], p<0.0001, паритет 4/4 (W64 §5). В W64 §5 и REVIEW-W64-ROUND2 §4 дефолт записан 0 — код с тех пор стал 1 | default-on |
| `FLASH_PPB_AHEAD` | 4 | Держит строки в пределах страйда приёмки | AHEAD=2 + `EVCEIL=64`: 938.2 (+21.7 %, p=0.0002) (W64 §5) | default-on |
| `FLASH_PPB_EVCEIL` | 0 | Верхний предел строк плана | 64 в арме AHEAD=2 (W64 §5) | default-on |
| `FLASH_ROWS_GEMV` | 65 (`MAXM+1`) | Порог семейства row-GEMV | порог уехал 33 → 65 вместе с `MAXM` и сменил ядро хвоста prefill (Р-6, REVIEW-W64-ROUND2 §5 п.5) | experimental |
| `FLASH_HC_DEC_MAX` | 64 (`MAXM`) | Потолок строк decode-HC | дефолт воспроизводит допредветочное условие, гипотеза отозвана; должен быть 32, пока пути не сравнены (Р-2, W64 §7 п.5) | do-not-use |
| `FLASH_MOE_G` | 9 | Групповая маршрутизация MoE (grouped GEMM) | `FLASH_BATCH_INVARIANT` требует > 0; негрупповой путь на > 32 строках — abort (REVIEW-W64-ROUND2 §7 п.3) | default-on |
| `FLASH_ROUTE` | 0 | Router K-split по числу строк | `=2` запрещён при `FLASH_BATCH_INVARIANT` (flash.cu:455-480) | default-on |
| `QE_DEC_GEMM` | 33 | Порог числа строк decode-GEMM | 33 теперь внутри [1, MAXM]; должен быть 0 или `MAXM+1` (Р-4, REVIEW-W64-ROUND2 §5 п.2) | do-not-use |
| `FLASH_ATTN_DEC` = 1, `FLASH_ATTN_DMIN` = 16, `FLASH_DEC_INV` = 1, `FLASH_ELC` = 0, `FLASH_FZAR` = 0 | там же | Пять переключателей семейств ядер, от которых зависит m | каждый — отказ `FLASH_BATCH_INVARIANT` при сдвиге; все 11 отказов прогнаны через env (W64 §6) | default-on (ELC/FZAR — off) |
| `FLASH_KV_BITS` | 8 | Бит KV-кэша: 8 = FP8, 4 = KV4 | 12 144 Б/токен на две карты; 4 бита двигают KL 0.0717 → 0.0742 и top-1 0.900 → 0.889 (REPORT-FOCUSED §5 п.11) | default-on |

## (d) MoE, ядра, производительность

| Флаг | Дефолт | Что меняет | Замер / основание | Статус |
|---|---|---|---|---|
| `QE_W8S` | 1 | INT8-формы `k_g12tc`; 0 — старые формы | 49 строк: 657/658 tok/s, паритет 0/4 — не лечит (REPORT-FOCUSED §1.1 п.11) | default-on |
| `QE_W8_HOIST` | 0 | Hoist в GEMV-ядре | 49 строк: 676/689, 0/4 (там же) | experimental |
| `QE_W4HX_MODE` | -1 (auto) | Выбор W4-ядра | 49 строк: 676/691, 0/4 (там же) | experimental |
| `QE_W4HX_HALF` | 32 | Половина W4-ядра | 49 строк: 677/692, 0/4 (там же) | experimental |
| `FLASH_ATTN_TC` | 0 (старые ядра) | Тензорные ядра в attention; KV4 требует ровно 2 | KV4-путь отказывает при других значениях (flash.cu:2667) | default-off |
| `FLASH_KV_ARCHIVE_GB` | 48 | ГБ host-архива KV | в армах 10 (REPORT-FOCUSED §2.3) | default-on |
| `FLASH_PREFIX_GB` | 8 | ГБ префикс-кэша | в армах 0.5 (там же) | default-on |
| `FLASH_EVICT_MIN_IDLE_S` | 0 | Минимальный простой перед вытеснением KV | NOT TESTED | experimental |
| `FLASH_EC_COPIES` | auto (64 на small-карте) | Копий экспертов в кэше | small-ветка, на 24 ГБ не включается — NOT TESTED | default-on |
| `FLASH_ROUTER8` | 1 | Fused router и квантизация MoE-входа на владельце | выключается отладочными `FLASH_STATS`/`FLASH_DBGHASH` (flash.cu:1399) | default-on |

## (e) Отладка и телеметрия

| Флаг | Дефолт | Что меняет | Замер / основание | Статус |
|---|---|---|---|---|
| `FLASH_LK_STATS` | 0 | Строка `[lkstats]` в лог: `lookup_share`, `corpus_picks`, rows/step | на ней стоят все lookup-числа и фит BENCH §4; без неё прогон нечитаем | default-off |
| `FLASH_GRAPH` | 1 | Захват CUDA-графа по форме шага | `=0` — первый шаг разбора расхождений по строкам (W64 §6) | default-on |
| `FLASH_BDUMP` | не задан | Дамп строк шага | инструмент, которым ищут первый слой расхождения (W64 §7 п.1) | default-off |
| `FLASH_DFLASH_DEBUG` | 0 | Синхронный D2H из `dfl_ctx` (первые 4 вызова) | внутри захвата графа это `cudaErrorStreamCaptureUnsupported` (REVIEW-W64-ROUND2 З-7) | do-not-use |
| `FLASH_KCHK` | 0 | Проверка ядра (ветка `k_*`) | служебный, меняет путь счёта | do-not-use |
| `FLASH_TEST_LINK_GBPS`, `FLASH_TEST_LINK_HOST` | 0 | Подмена измеренной полосы линка | для стенда без GPU; `topo.sh` не запускался (REPORT-FOCUSED §6) | do-not-use |
| `QE_EXIT_HOOK_S` | 5.0 | Окно хука на выходе процесса | watchdog и завершение по коду 75 (watchdog.cu:156) | default-on |

Четыре имени встречаются в доках, но не в `src/`: `FLASH_ROW32` (планировался для локализации строки 32,
не реализован — место нашлось аудитом, W64 §4), `FLASH_PF_ROUNDS` и `QE_HANG_S`/`QE_DIAG_LOG` (серверные,
их видит `--roots src,server`). Это не флаги движка, и в таблицы они не попали.

## Правила

1. **Новый механизм приходит с флагом.** Ветка, которую нельзя выключить без правки кода, не мержится: откат — это `FLASH_X=0`, а не revert.
2. **Дефолт — выключено.** `default-on` получает только то, для чего есть замер на этом стенде: арм в `bench/w64/results/`, n ≥ 2 и CI, вердикт по `stats.py` (BENCH §2), либо явное решение владельца с датой в комментарии кода. «Выглядит безопасно» — не основание.
3. **Строка в этом файле обязательна.** Флаг без строки здесь — незавершённая фича; `python3 bench/w64/flags.py --undocumented --filter FLASH_` не должен расти от нового кода. Дефолт в строке сверяется с кодом, а не с этим файлом.
4. **Мёртвый флаг удаляется, а не документируется.** «Читается, но не может изменить поведение» — дефект: убрать чтение и переменную. Инертный флаг, который оживает только под другим флагом, помечается `do-not-use` и называет своего хозяина — так помечены `FLASH_LK_*` под `FLASH_LK_AIMD`/`_EMA`.
5. **Измеренный выигрыш становится дефолтом.** Выигравший флаг, оставшийся `default-off`, — долг в этой же таблице: сейчас так у `FLASH_PP_LOOKUP` (3.2–3.4×) и у `FLASH_BLK_LMAX=31` (рабочая ширина против дефолта 8/16).
6. **Флаг не заменяет гейт.** Включение по умолчанию требует паритета 4/4 на копирующих запросах и CI, не включающего ноль; «+N % с одного прогона» — шум 5–20 % (BENCH §2).

Реестр пересобирается за один проход парсера; если строка расходится с кодом — верен код, строку править.
