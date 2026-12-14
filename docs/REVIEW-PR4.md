# Ревью PR4: `pr/4-drafter-guards` (69b4c7e «verify up to 64 rows» + 53c0067 «drafter warmup and plan-width guards»)

База `df5f18d`; читал дифф обоих коммитов и исходники на вершине ветки. Три новых CPU-теста собраны clang++ и
прогнаны — все зелёные (то есть найденное не объясняется «не собирается»). Итог: **2 BLOCKER, 8 RISK, 8 NOTE**,
одобрять нельзя. Фокус (таблица окон драфтера, мьютекс, reset, MTP-only hook, warn-vs-abort) разобран в B2/R1-R3/N5.

## BLOCKER

**B1. `k_moe_gu_g` не умеет >32 строк на job — тихая порча выхода MoE при m=33..64.**
`src/flash/flash_kernels.cuh:6800` (`constexpr int NT = 4`), `:6812` (`nt = (cnt + 7) >> 3`, до 8), все циклы по
строкам ограничены `j < NT` (`:6822-6829`, `:6937-6954`). `cnt` — это row list job'а из `k_jobs`, а у shared expert'а
(обязателен чекпоинту, `flash.cu:2287`) `cnt == m` всегда; при m>32 строки 32..63 в `acth` не пишутся, но
`k_moe_dn_g` их читает (`:7061`, цикл `t0` до `cnt`) и добавляет к `part` со старым содержимым буфера — токены
второй половины широкого шага считаются по мусору, без ошибки. Достижимо штатно: один запуск берёт
`per = MAXM/(kb+1)` последовательностей (`flash_capi.cpp:8419`) = 8x8 или 16x4 = 64 строки; плюс lookup-строки до 64
у одной последовательности (`flash_capi.cpp:8142`). Это класс «k_bmeta с 1 блоком 32 потоков», но в MoE.
Fix: два прохода по 8-строчным тайлам, как в `k_moe_dn_g:7061` (`for (t0 = 0; t0 < cnt; t0 += 8*NT)`), либо `NT = 8`
с замером регистров; `static_assert(8*NT >= MAXM)`.

**B2. Warm-guard ложно срабатывает на законных шагах «бюджет ответа исчерпан» — под `FLASH_DRF_WARM_STRICT=1` аборт.**
`flash_batch.cuh:1134-1136` передаёт `offered = rows - 1`, `acc += e[0]-1`. Шаг слота с `remain == 1` получает
`lim = min(kb, remain-1) = 0` (`flash_capi.cpp:8113`), принять не может ни одного драфта, но `rows = kb+1` — в окно
пишется «предложено kb, принято 0». Последний шаг каждого ответа такой; при `max_tokens=1` (`qe_set_limit`,
`server/engine.py:590`) **каждый** запрос — ровно один такой шаг. Сброса окна на новый промпт нет (R1), поэтому 32
таких запроса на слот заполняют окно → «the mtp drafter ran 32 steps with ... none accepted» и, под STRICT,
`qe_fatal_check()` в живом сервисе на здоровом драфтере. Fix: считать только драфты, которые лимит мог принять:
`offered = min(rows - 1, lim)`, `lim` уже лежит в `bseg_h_[MAXM + i]` (`flash_batch.cuh:872`); при `lim == 0` не учитывать.

## RISK

**R1. `fg_warm_reset` / `fg_warm_forget` не вызываются нигде.** `flash_guards.h:105-117`; на ветке вызовы только в
тесте, а комментарий `:104` обещает «a new prompt on a slot (position 0): its window starts over». Окно смешивает
разговоры (мёртвый драфтер маскируется приёмами прошлого диалога до одного окна; шаги `lim=0` копятся — B2),
а после `dfl_drop` (`flash_dfl.cuh:1821`) окна с ключом-указателем на переиспользованный `Worker*` дают ложный отказ.
Fix: звать `fg_warm_reset(worker, slot)` там, где слот получает новый промпт (`flash_capi.cpp:7337-7338`,
`flash_pp.cpp` приём слота в `bg_run`), `fg_warm_forget(this)` — в `Worker::dfl_drop`.

**R2. Guard выключен для любого шага с >1 сегментом.** `flash_batch.cuh:1134`: `has_mtp_ && bnseg_ == 1`. Но MTP-блок
работает и при `nseg > 1` (`:787`), и именно так идут многопоточные запросы (в цитируемом инциденте отказ проявился
«на втором запросе»). Данные для сегмента уже есть в том же цикле (`bslots_[i]`, `bsrow_h_`), условие ничем не
обосновано. Fix: убрать `bnseg_ == 1` — цикл `for (i < bnseg_)` уже на месте.

**R3. В окно «mtp» попадают n-gram/lookup-драфты, и живой lookup маскирует мёртвый MTP.** `offered = rows-1`
(`flash_batch.cuh:1135`), а `rows` может быть `1 + L` lookup-драфтов (`flash_capi.cpp:8141-8142`); `acc` считает
принятые среди них. Ключ `drafter` разделяет режимы, которых в этом дереве нет (`drafter=1` не передаётся), и не
разделяет lookup и MTP. Fix: учитывать шаг только при `rows - 1 == batch_rps() - 1` и передавать
`offered = batch_rps() - 1`; lookup-приёмы в счёт MTP не брать.

**R4. Plan-width guard (второй headline PR) не вызывается — мёртвый код, тест закрепляет несуществующий вызов.**
`flash_guards.h:132-135`; вызовов в `src/` нет (только `tests/flash_guards_unit.cpp:115,137`). Сам тест
(`:139-160`) пишет, что «since 180f71c the guard is called with the CLAMPED plan», а `EXPECT(kl > kd)` (`:156`)
фиксирует как норму именно недо-запись, которую guard должен ловить. Fix: вызвать `fg_width_check(min(kv,C), kd)`
в точке записи DFlash2-драфтов (на ветке, где цепочка есть) либо убрать header+тест и не заявлять вторую проверку.

**R5. `flash_ycond.h` не подключён к движку: тест проверяет копию логики, а не `hc_read`.** `flash.cu:6989-7002` не
включает `flash_ycond.h` и не вызывает `ycond::plan/ceiling` (сам фикс `m > hc_dec_max` верен — см. «чисто»);
`tests/yflush_unit.cpp` останется зелёным при любой будущей регрессии в `flash.cu`. Плюс расхождение:
`ycond::ceiling` (`flash_ycond.h:21`) трактует `raw < 0` как `MAXM`, движок — буквально, поэтому `FLASH_HC_DEC_MAX=-1`
(привычная тут конвенция) гонит все чтения по prefill-mid пути с `flush_y`. Fix: `#include "flash_ycond.h"` в `flash.cu`
и считать `hcs/mid/flush` через `ycond::plan(m, ycond::ceiling(env_int(...), MAXM), ...)`.

**R6. Ослаблен контракт C API по числу слотов.** Документировано `server/qe_capi.h:99` (`out[i*64..]`, `n <= 32`),
вызывающий аллоцирует 32x64 и `cnt[32]` (`server/engine.py:207-208`). В движке было `CHECK(n <= MAXM)` (=32), стало
`n <= MAXM` при `MAXM=64` (`flash_capi.cpp:8235`): внеконтрактные 33..64 слота теперь не отвергаются и пишут за
`cnt[32]`. Fix: `CHECK(n >= 1 && n <= kMaxSlots)` (`flash.h:160`).

**R7. Память: MAXP 17->64 и IDX_TAIL 32->128 раздувают state слота, цифр в коммите нет.** `flash.h:120,228`;
per-slot per-layer `ik_tail` (`flash_seq.cu:256`) = `IDX_TAIL*IDX_HD*4` — 64 KiB/слой/слот вместо 16 (49 слоёв:
+2.3 МБ/слот); `conv_pend/rec_pend/ple_pend` по `MAXP` (`flash.cu:3351-3356`, `flash_seq.cu:252-256`) до 3.8x
(`ple_pend` +1.9 МБ/слот). При 32 активных слотах это сотни МБ на карту (ср. свою оценку блока «~117 MB Qwen4»,
`flash_capi.cpp:1629`), а бюджет экспертного кэша считается от свободной VRAM. Fix: посчитать блок слота и положить
цифру в commit message и в лог `slot state block`; рассмотреть `MAXP=48`.

**R8. Конфиги `FLASH_MOE_G=0` / `FLASH_ROUTE=2` теперь абортят на m>32, хотя рядом тот же файл умеет 64 строки.**
`flash.cu:8470` (`CHECK(nt <= 4, ...)`) и `:8512` (`CHECK(false, "FLASH_MOE_DN_FX handles at most 32 rows ...")`),
тогда как для wf=0 стоят `NT_LAUNCH` с тайлами 5..8 (`:8504`, `:8516`). Документированный флаг теперь валит сервис на
первом широком шаге вместо отказа на старте. Fix: считать строками (`NT_LAUNCH`) либо fail-fast в загрузке конфига.

## NOTE

**N1.** `k_lk_agree` запущен 128 потоками (`flash.cu:12460`), но `__any_sync` + `i == 0` (`:12432-12441`) — в `lkdiff_`
попадают расхождения только слов 0..31, новые слова 32..64 теряются (диагностика).
**N2.** `dn_g_attrs` (`flash.cu:2662-2681`): `static char done[64]` без синхронизации и игнор результата
`cudaFuncSetAttribute` — ошибка opt-in всплывёт позже как CUDA launch error. Fix: once-флаг + проверка ошибки.
**N3.** Ссылки на документацию битые: `docs/DEAD-ENDS.md` (items 1/2), `docs/GUARDS.md §6`, `docs/TEST-GAPS.md` в
ветке отсутствуют (`docs/` = advanced/api/benchmarks/convert/formats/hardware/models/windows); мотивация guard'а
непроверяема, а пользователь видит в stderr путь к несуществующему файлу (`flash_guards.h:78,124`). Fix: включить
DEAD-ENDS/GUARDS в PR или убрать ссылки.
**N4.** `step_budget.h:11` утверждает, что «the engine includes this header from flash.h»: не подключает; `kMaxStepOut`
(`flash.h:153`) и `kStride` (`step_budget.h:21`) заданы дважды, тест пройдёт и при расхождении. Fix: include +
`static_assert(flashstep::kStride == kMaxStepOut && flashstep::kRows == MAXM)`.
**N5.** В warn-режиме мёртвый драфтер печатает строку каждые 32 шага бесконечно (окно сбрасывается и снова падает;
латча «сказать один раз» нет, `flash_guards.h:90-101`). Fix: латч на (worker, slot, drafter).
**N6.** `k_spec_rows_k0` — 32 потока, адресация строки по `threadIdx.x`, а `CHECK` разрешает `n <= MAXM = 64`
(`flash_batch.cuh:1063,1081`). Сейчас недостижимо (`kMaxSlots = 32`), но это ровно мина `k_bmeta`. Fix:
`CHECK(n <= kMaxSlots)` или `<<<1, MAXM>>>`.
**N7 (тесты).** Нет ни одного теста на 33..64 строки: арм «один корпус, c=1 и c=8/16, сравнить выход» поймал бы B1.
`step_budget_unit` моделирует свою `write_slot`, а не цикл `ppb_step`; `flash_guards_unit` проверяет `fg_warm_reset`
(мёртвый) и не проверяет шаг с `lim == 0` (B2); `yflush_unit` не связан с `flash.cu` (R5). Все три CPU-only и не
линкуют движок — «вызывается ли guard из движка» не проверяется вообще.

**N8.** `lkb::seg_rows` (`lk_budget.h:50-55`) считает `rem == 0` (бюджет исчерпан) как «без лимита»: `remcap = 1 << 20`,
поэтому допущенный в пайплайн слот с `rem = 0` получит до `MAXP` строк и `lim = cr - 1`. Сейчас спасает только
`bg_task`'s `stop` при `rem == 0`; это тот же паттерн, что `bool(-1) = success`. Fix: отдельно обрабатывать `rem == 0`
(отказ/1 строка, `lim = 0`).
## Что чисто (явно)

- **Корректность, кроме B1:** 64-битные nf-маски согласованы (`flash_capi.cpp:744-751,8056-8060`,
  `flash_pp.cpp:926-931,1227-1229`, `flash.h:1626-1627,2441`); `k_bmeta<<<1,MAXM>>>` (`flash_batch.cuh:768`) — верный
  фикс; `k_argmax_conf_final` 64 потока (`flash.cu:9176`) и `k_vtok_lk` со strided-циклом (`flash_kernels.cuh:7378-7380`)
  корректны; `s<64` в `k_lk_scan*`/`k_lk_pick_b`/`k_lk_emit` в пределах 65-словного `lk_` (`flash.h:2446`) и 32-словного
  хвоста `em_` (хост читает только `[0]`,`[31]`, `flash.h:1027-1028`); clamp в `k_accept_b` (`flash_kernels.cuh:332-335`)
  — no-op по построению, но безопасен.
- **Ресурсы/алиасинг, кроме R7:** динамический smem `k_moe_dn_g` (64 KiB при FX) с opt-in на все 8 инстанцирований
  (WF 0/1/4/5 x FX) и латчем на устройство (`flash.cu:2662-2681,8462-8463,8499-8500`) — бюджет sm_86 (99 KiB) соблюдён;
  `dn_g_smem` совпадает с раскладкой `sacc_a`; `jw_/jrow_/acth` растут с `MAXM` (`flash.cu:3534-3536`).
- **Конкуренция:** таблица guard'а под одним мьютексом, иных shared static нет (`flash_guards.h:47-58`);
  `fg_warm_note` вызывается из `batch_finish`, т.е. вне CUDA-graph capture (`batch_body` его не зовёт); ключ кэша
  графов учитывает `nseg/k/ragged m`, распределение строк читается с устройства (`flash_batch.cuh:917-918`) —
  коллизий новых форм нет; `nfa` — `atomic<unsigned long long>` с `fetch_or`.
- **API/ABI, кроме R6:** stride 64 задокументирован (`server/qe_capi.h:99`) и совпадает с буфером вызывающего
  (32x64, `server/engine.py:207-208`); `static_assert(MAXM <= kMaxStepOut)` (`flash.h:154`); clamp `R*rows` в
  `ppb_step` (`flash_capi.cpp:7946-7951`) вместе с `rmax = min(R, 64/(kb+1))` (`:7907`) держит `R*rows <= 64` в обоих
  случаях `kb+1 < 64/R` и `kb+1 > 64/R` — проверено арифметикой.
- **Фикс 48cbd44 сам по себе верен:** `hc_read` теперь `hcs = ... && m <= hc_dec_max`,
  `flush = !hcs && (m > hc_dec_max || !fuse || !R2_)`, mid при `m > hc_dec_max` (`flash.cu:6989-7002`) — совпадает с
  `ycond::plan`; замечание R5 только про то, что это не связано тестом.

Итог: 2 BLOCKER, 8 RISK, 8 NOTE. Не одобряю, пока не закрыты B1 (тихая порча вывода при m>32) и B2 (ложный
аборт на здоровом драфтере), а R1/R4 не приведут обещанные в commit message проверки в рабочее состояние.
