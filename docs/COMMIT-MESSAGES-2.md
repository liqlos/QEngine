# Сообщения коммитов pr/1..pr/6: второй проход (независимый, скептический)

Читал: `%B` каждого коммита, `git diff df5f18d..<ветка>` и дельту `<родитель>..<ветка>`. Важно:
pr/2, pr/3 и pr/4 стоят поверх 69b4c7e, поэтому `df5f18d..pr/N` несёт ещё и pr/1; всё ниже
проверено по собственной дельте ветки. Сборка и GPU не запускались — только диффы и grep по точкам
вызова. Вопросы: воспроизводится ли число из текста (арм, сценарий, concurrency); не обещает ли
текст того, чего нет в диффе; какое изменение поведения спрятано (дефолт, CHECK, форма вывода);
задержал бы я PR до раскрытия риска.

## pr/1-wide-verify (69b4c7e) — блокирую
Спрятано: «opt-in» не opt-in, а дефолт, и на этом дефолте половина батча теряет общий эксперт.

- `MAXM` — не только потолок, он же множитель плана: `kb = min(e->k, MAXM/gmax - 1, kcap)`
  (`flash_capi.cpp:8272`). Дефолты: 16 слотов (`flash.h:211`), `mtp_k=3`
  (`server/model_profile.py:44`). При 16 слотах `MAXM/gmax - 1` даёт 3 вместо 1, т.е. шаг несёт
  **64 строки вместо 32**, порог — 9 одновременных последовательностей (9*4 = 36). Тезис «opt-in
  through FLASH_BLK_LMAX» неверен: `FLASH_BLK_LMAX` — про lookup-план, ширину шага задаёт `MAXM/gmax`.
- На 64 строках общий эксперт считается не для всех: `k_moe_gu_g` объявляет `constexpr int NT = 4`
  (`flash_kernels.cuh:6800`) и пишет слоты 0..31 (`if (j < nt)` при `j < 4`), а в его списке все m
  строк (`hit = true` для shared); `k_moe_dn_g` читает `acth` до `cnt` строк (`t0 += 8`), а `acth_`
  не обнуляется (`flash.cu:3533` — только аллокация). Строки 32..63 получают вклад общего эксперта
  прошлого шага: тихо, без CHECK. «The 5..8 tile ladder» закрыт в `NT_LAUNCH`, но не в этом ядре.
- `IDX_TAIL` 32 -> 128: 4x памяти на слой на карте и 4x байт на перенос хвоста индексера между
  стадиями (`flash_pp.cpp:1421,1451`). Не измерено. Порог «run ahead» `toks + kb + 1 <= 64` ->
  `<= 128` (`flash_capi.cpp:7921`) меняет каденцию выдачи на дефолтном пути — в тексте нет.
- `dn_g_attrs` зовёт `cudaFuncSetAttribute` без проверки результата (FX: 64 KiB smem): где атрибут не встанет, падение на первом MoE, не сообщение при старте.
- Числа не воспроизводятся: «32 rows are 3.2-3.4x» — нет базы, единиц, флагов, конфигурации; `sha256 e405689e2fa1379c` — 16 hex-цифр, не sha256; «flag matrix 12/12» — состав не назван. Если 3.2-3.4x — скорость на 32 строках того же конфига, база была бы около 300 tok/s; 993.8 tok/s на 32 строках из pr/3 с этим не сходятся.
В текст (en): "`MAXM` is a plan multiplier, not just a ceiling: the batched step plans
`kb = min(k, MAXM/gmax - 1, kcap)`, so with the defaults (16 slots, mtp_k=3) the step carries 64 rows
from 9 concurrent sequences and the 33..64-row path is the default, not opt-in; the grouped
up-projection still tiles 32 rows (`k_moe_gu_g`, `NT = 4`) while `k_moe_dn_g` reads `cnt` rows of an
`acth` nobody rewrites above row 31, so half the batch loses the shared expert silently — do not land
this until that kernel is widened."

## pr/2-evrows-budget (d597291)
1. В диффе нет обещанного: «FLASH_PP_LOOKUP reads 0 in bg_task now, not 1» — на базе `df5f18d` умолчание уже 0 во всех четырёх точках (`flash_capi.cpp:5315,7782`, `flash_seq.cu:334`, `flash.cu:3751`); новое чтение в дельте одно — `evlk = env_int("FLASH_PP_LOOKUP", 0)`.
2. Следствие не сказано: на дефолтной конфигурации PP блок EVROWS **не исполняется**, и дефолт
   получает только новое `lkb::cap`, а оно сужает план: `cap(32,4,2)` 22 -> 5, `cap(32,8,2)`
   10 -> 2 (ожидания теста переписаны под это). «Дефолт стал уже» в тексте не звучит.
3. Числа: «fixed 31 rows» и «saturation» — без модели, карт, слотов и concurrency; 751.3 -> 777.0 и
   814.1 -> 823.9 из текста не воспроизводятся; «parity 4/4» — чего именно, не сказано.
В текст (en): "EVROWS is inert on the default configuration: `FLASH_PP_LOOKUP` already defaults to 0
in the PP path, so with no env set the pipeline takes only the new `lkb::cap`, which narrows every
multi-slot plan (`cap(32,4,2)`: 22 -> 5); both arms below were measured with `FLASH_PP_LOOKUP=1`, and
there is no `FLASH_PP_LOOKUP` default change in this diff."

## pr/3-batch-invariant (e4c714b)
1. Переключатель не включается одной переменной, а текст говорит «pins ... FLASH_HC_DEC_MAX at
   least MAXM». В коде `hcm = env_int("FLASH_HC_DEC_MAX", 32)`, MAXM после pr/1 = 64, и
   `if (hcm < MAXM) CHECK(false, ...)` (`flash.cu:457,473`): на дефолтах серии `FLASH_BATCH_INVARIANT=1`
   **падает**. Значит -5.6 % снято с `FLASH_HC_DEC_MAX=64` — второе, не названное изменение для строк 33..64.
2. Отказ — это `CHECK(false, ...)`, т.е. abort, причём `batch_invariant()` зовётся из инициализатора
   файловой static-переменной `g_rows_min`, т.е. до `main` и до конфигурационного лога сервера.
   «Refused by name» читается как ошибка конфигурации, а это падение процесса.
3. 993.8 tok/s при 32 строках противоречит «3.2-3.4x» из pr/1: одна из двух цифр не про этот
   конфиг. «49-row parity is still 2/4» — 49 строк и «parity» не определены.
В текст (en): "The switch is not self-contained: with this tree's defaults `FLASH_HC_DEC_MAX` is 32
and `MAXM` is 64, so `FLASH_BATCH_INVARIANT=1` alone aborts at startup; the 5.6 % arm was measured
with `FLASH_HC_DEC_MAX=64`, a second and unstated change; every refusal below is a process abort
(`CHECK` from a file-scope static initializer, before `main`), not a configuration error."

## pr/4-drafter-guards (53c0067)
1. Второй guard не реализован: `fg_width_check` объявлен и покрыт тестом, но **не вызывается в src/
   ни разу**; `fg_warm_reset` и `fg_warm_forget` — тоже. В движке один вызов `fg_warm_note`
   (`flash_batch.cuh:1136`), так что «requires the drafts a step wrote to equal the drafts its plan
   carries» в бинарнике отсутствует; тест фиксирует и то, что с зажатым планом `min(kv, C)` условие тавтологично.
2. Хук стоит только при `has_mtp_ && bnseg_ == 1` — батчевый сервис (c>1) не сэмплируется, а
   `drafter` в вызове всегда 0, поэтому обещанное «an MTP acceptance cannot mask a dead DFlash2
   window» в этом дереве нечем проверить: DFlash2-цепочка, как сказано, на форке.
3. `offered` передаётся как `rows - 1`, т.е. план, а не предложенные драфты: окно из 32 шагов с
   широким планом и нулём принятых считается мёртвым драфтером, и при `FLASH_DRF_WARM_STRICT=1` это
   abort здорового сервера на честно низком accept (код/JSON). Порог 32 назван «the value the fork
   measured with», но что мерили — не сказано.
В текст (en): "The width check is defined and unit-tested but has no call site in `src/`, so the
second guard this message announces does not exist in the binary; the warmup hook runs only for
`has_mtp_ && bnseg_ == 1` (c=1) and passes the plan (`rows - 1`) as drafts offered, so
`FLASH_DRF_WARM_STRICT=1` can abort a healthy server whose accept rate is honestly low."

## pr/5-prefill-timer (f30ddb8)
1. Флаг переключает режим, а не только дедлайн: `turns = turns or adm.pf_timer` (`server/app.py`)
   уводит сервер в turn-цикл, и выключаются **два** механизма справедливости: `qa` (queue-aware split)
   и `FLASH_PPB_DSHARE` -> 0.0 (`flash_pp.cpp`, srv_decode). В тексте — «the decoder time-share
   window» в единственном числе.
2. `FLASH_PPB_MB_MIN` 4096 -> slice 2048 (`flash_capi.cpp`, ppb_submit): комментарий рядом в том же
   файле оценивает 4096 против 2048 как 1.67 s против 2.56 s на 32K промпте (3 карты). Арма на
   длинный промпт нет, а текст утверждает «no pass is split».
3. Метрика `tasks/h` — из `bench/agentload.py`, т.е. из pr/6, который сам себя называет candidate;
   в сообщении артефакт не назван. «The pre-registered gate is not taken» — значение гейта не
   названо; burst p95 дан без абсолютов, в отличие от остальных чисел.
В текст (en): "`FLASH_PF_TIMER` is not only a deadline: it forces the turn-based loop and switches
off two fairness mechanisms (the queue-aware split and `FLASH_PPB_DSHARE`), and it halves the
engine's minimum prefill micro-batch (4096 -> 2048), which the comment it replaces prices at 1.67 s
vs 2.56 s for a 32K prompt on 3 cards; the tasks/h figures come from `bench/agentload.py` (PR 6,
self-described candidate) and the pre-registered gate value is not stated."

## pr/6-agentload (8f7db91)
1. Дефолтный прогон — не та конфигурация, которую описывают флаги: `probe_transport` ставит
   `cfg["stream"] = True`, а `run_load` затем `cfg["stream"] = bool(probe["stream"])`: `--stream`
   (дефолт False) перетирается возможностями сервера. Форма запроса зависит от сервера, а TTFT есть
   только в стриминговом режиме.
2. Воспроизводимость: тело `{model, messages, max_tokens, temperature}`, `temperature` 0.2 по
   умолчанию, `seed` и `top_p` не передаются, повторов и оценки разброса нет. «Two runs with the same
   seeds are comparable» верно только для детерминированного сервера, каковым дефолт не является.
3. `--self-test` (и CI) идёт через подставной транспорт: HTTP-путь и стриминг им не проверяются.
   Задачи (retrieval/JSON/edit/арифметика) ограничивают число сложностью набора, а не агентом; в
   тексте смягчено до «our task mix», но не сказано, что число — мера формы нагрузки.
В текст (en): "The default run is not the configuration the flags describe: `probe_transport`
force-enables streaming and `run_load` then overwrites `--stream` with the server's capability; the
request body carries `temperature` 0.2 with no `seed` and no repeat protocol, so goodput has a
run-to-run sampling variance the report does not estimate; and `--self-test` stubs the transport, so
CI never exercises the HTTP/stream path."

## Итог
Наибольшее скрытое изменение поведения — pr/1: он меняет не потолок, а план дефолтного шага
(32 -> 64 строки с 9 последовательностей), и на этом дефолте половина батча молча теряет общий
эксперт. Дальше: pr/3 (abort на дефолтах), pr/2 (дефолт стал уже, арма нет), pr/4 (обещанный guard
отсутствует), pr/5 (смена режима и двух механизмов справедливости), pr/6 (дефолт стриминговый,
разброс не оценён).
