# REVIEW — PR 2 `pr/2-evrows-budget` (df5f18d..d597291)

Adversarial-ревью ветки: diff + `git show <branch>:<path>`, новые CPU-тесты собраны и прогнаны локально
(`lk_budget_unit`, `step_budget_unit`, `yflush_unit` — все зелёные). Механика аккуратная, но два блокера;
в двух местах защита написана и не подключена. Чистые категории — в конце.

## BLOCKER

### B1. `FLASH_HC_DEC_MAX` не клампится к MAXM → prefill идёт в decode-HC ветку (тихо неверный вывод)
`src/flash/flash.cu:6987` (`hc_dec_max = env_int("FLASH_HC_DEC_MAX", 32)`, без клампа), `:6988`, `:6999`, `:7000`.
Было `hcs = hcs_ && w.uq && m <= MAXM` (компиляторная граница), prefill туда попасть не мог; теперь граница — env.
`hc_read` зовут и на prefill: `flash.cu:10566` (`mc` <= PFM=512), `:10582` (`n` — все строки батча), `:10688`.
При `FLASH_HC_DEC_MAX >= 65` для такого чтения `hcs == true`, и 512 prefill-строк уходят в split decode-ветку
(`k_hcd_s`/`k_hcu` через `NT_LAUNCH`, лестница покрывает максимум 8 тайлов = 64 строки, `flash.cu:404-414`): строки
выше 64-й остаются с предыдущего слоя — тот же 33-row баг, который коммит чинит, только на prefill. `mid`
(`m > hc_dec_max`) там тоже false, т.е. отдельный staged mid не запускается (ср. предупреждение самого автора в
`flash_ycond.h:17-20` про «misconfiguration that would make a large prefill read take the decode kernel»).
Почему missed: гвард уже написан в этом же коммите — `ycond::ceiling(raw, maxm)` (`flash_ycond.h:21`), тест даже
проверяет `cm <= MAXM`, но движок `ycond` не включает и не вызывает (grep: только сам заголовок и
`tests/yflush_unit.cpp`) — тест проверяет копию правила, а не shipped-условие.
Fix: `#include "flash_ycond.h"` в `flash.cu`; `const int hc_dec_max = ycond::ceiling(env_int("FLASH_HC_DEC_MAX", 32), MAXM);`
и заменить инлайн hcs/mid/flush на `const ycond::Plan yc = ycond::plan(m, hc_dec_max, w.uq, hcs_, fuse, R2_ != nullptr);`

### B2. Широкий шаг 33..64 строк в негрупповом MoE — это `CHECK`, т.е. abort сервера (FLASH_MOE_G=0 / FLASH_ROUTE=2)
`src/flash/flash.cu:8510` (FX: `else CHECK(false, "FLASH_MOE_DN_FX handles at most 32 rows (m = %d): the
fixed-point down-projection is an", m);` — сообщение обрезано) и `:8468` (`CHECK(nt <= 4, ...)` внутри `moe_wf`
для WF 1/4/5). `grouped` (строка 8403) выключается при `FLASH_MOE_G=0` и `FLASH_ROUTE=2`, `dn_fx_` включается от
`FLASH_ATTN_CHUNK=1` (`flash.cu:3516`). До ветки m>32 не было, теперь это норма: `kb = min(e->k, MAXM/gmax - 1, kcap)`
(`flash_capi.cpp:8272`) при 8 слотах даёт `m = 8*(kb+1)` = 40..64. Итог: Qwen4-35B + `FLASH_ROUTE=2` + c>=7, или
`FLASH_MOE_G=0` + FX, роняет сервер. Коммит-сообщение обещает «lift the ceiling to 64 ... the FX MoE CHECK», а
ветки не подняты, а запрещены — при том что `k_moe_gu`/`k_moe_dn` генеричны по NT (`xr[NT]`, `acc[NT][4]`,
`flash_kernels.cuh:6380-6388`), и `NT_LAUNCH` уже инстанцирует 5..8 для не-FX (`flash.cu:8502-8514`).
Fix: дописать `else if (nt == 5..8)` в обе ручные цепочки (`k_moe_dn<5..8, true, false, WF>`, `k_moe_gu<5..8, WF>`),
`CHECK` оставить только для `m > MAXM`, сообщение дописать.

## RISK

### R1. Гвард KV-room в `bg_task` считает строки по плану вызывающего, а не по фактическому запуску
`src/flash/flash_pp.cpp:1278` (`nr = std::max(rps, std::min(b.rows > 0 ? b.rows : rps, MAXP))`) → `:1287`
(`b.pos + nr + 2 > b.room`) и `:1020`. EVROWS поднимает строки выше `b.rows`: план `brows()` — 4 строки при 16
слотах и kb=3 (`flash_capi.cpp:8130-8132`), а `alloc_rows`/`row_ceiling(MAXM, n, bk_)` (`flash_pp.cpp:1183-1186`)
дают до 30 на сегмент. Шаг пишет KV на `rows - nr` строк дальше проверенного; `ensure_region` тоже считался по
`rw`=17, а не по ceiling (`flash_capi.cpp:7826-7828`, `:8326-8329`). При дефолтах (`reserve=1024`, `period=1536`,
`flash_capi.cpp:700`) запас ~период и порчи нет, но `FLASH_SLOT_RESERVE` настраивается — при малом резерве шаг
выходит за регион в соседний слот или за `ctx`, без CHECK.
Fix: `nr = std::max(rps, g.currows[i])` в `:1287` и `:1291`, `b.pos + std::max(k+1, g.currows[i]) + 2` в `:1020`.

### R2. EVROWS обходит шаг квантования строк и раздувает кэш CUDA-графов
`flash_capi.cpp:8136-8139`: `L = L / lq * lq` с комментарием «few total-row shapes, so few cached batch graphs»
(`FLASH_BLK_Q=4`). `alloc_rows` отдаёт произвольные строки (water-fill по одной), ключ графа содержит
`ragged ? m : 0` (`flash_batch.cuh:917`), кэш `bgraphs_` — `std::map` без LRU (`flash.h:1494`). На 4 сегментах с
ceiling 30 это десятки новых форм на каждый `(nseg,k)`: лишние capture/instantiate, первые прогоны eager, а при
OOM `inst_graph` дропает все графы карты. Замера нет.
Fix: квантовать `out[i]` вверх до 4 в `alloc_rows` (как `brows`).

### R3. `row_ceiling()` применён на сегмент, а его обоснование — на запуск (до n×14 маргинальных строк)
`src/lk_budget.h:53-64` («the paid marginal work of one launch is the 14 rows») → `flash_pp.cpp:1183` отдаёт это как
per-segment `ceiling`, а `alloc_rows` раздаёт `slack = maxm - n*base` (до 52 строк). При n=4/kb=3 ceiling=30: один
сегмент может взять 30, запуск — все 64 (маргинальных 52 вместо 14). Корректность цела, но экономика, на которой
построены заявленные +3.4% «at a fixed 31 rows», на 64 строках не проверялась (break-even в комментарии — 0.4
принятых токена/строка при 16 драфтах).
Fix: считать ceiling бюджетом запуска (`min(MAXM, n*(kb+1)+14)` и зажимать `sum(out)`) либо переписать док и
добавить арм на насыщении.

### R4. EVROWS мёртв в дефолтной конфигурации, хотя заявлен «on by default»
`flash_pp.cpp:1154`: `evlk = env_int("FLASH_PP_LOOKUP", 0) != 0` — дефолт 0 (`flash_capi.cpp:7789`,
`flash_seq.cu:334`). Т.е. `FLASH_PPB_EVROWS=1` по умолчанию не делает ничего, пока оператор не включит lookup;
сообщение коммита описывает не shipped default. Плюс `brows()` при `q.blk <= kb` возвращает `kb+1`
(`flash_capi.cpp:8124`), так что и изменение `cap()` на дефолтном пути не наблюдаемо — а сам EVROWS-путь не покрыт
ни одним армом.
Fix: арм `FLASH_PP_LOOKUP=1` × `FLASH_PPB_EVROWS=0/1` × c=1/4/8 в регрессию.

## NOTE

### N1. Off-by-one 64-строчного пути: `out[31]` (длина матча) всё ещё затирается
`flash_kernels.cuh:7354` (`out[31] = s;`) и `:7357` (`if (i < 31) out[1+i] = ...`): `i == 30` пишет `out[31]`, так что
при `L >= 31` (а `lk_lmax_` теперь до MAXP-1 = 63, `flash.cu:3749`) `lookup_match()` (`flash.h:1028`) возвращает id
токена вместо длины. Читается только диагностикой (`flash_main.cpp:1670`), но это именно новый диапазон MAXP=64.
Fix: перенести `out[31] = s;` после цикла (или `if (i < 30)`).

### N2. `alloc_rows` может вернуть больше `maxm` — вопреки контракту
`src/lk_budget.h:107`: `if (maxm <= n * base) return sum;` отдаёт `n*base > maxm` (проверено: n=4,kb=2,maxm=8 → 12),
а `:98` обещает «sum(out) <= maxm by construction, so the CHECK(m <= MAXM) ... cannot trip». Через единственного
вызывающего недостижимо (`kb = min(e->k, MAXM/ncall - 1, kcap)` и `n <= ncall` ⇒ `n*base <= MAXM`), но тест знает
только `maxm=64`.
Fix: `return std::min(sum, maxm);` + кейс в `tests/lk_budget_unit.cpp`.

### N3. `row_ceiling` считает plain-строки как `max(1,kb)+1`, `alloc_rows` — `kb+1`
`lk_budget.h:61` (`k = std::max(1, kb)`) против `base = std::max(0, kb) + 1` (`:104`) и доки «nrun * (kb + 1)»: при
kb=0 ceiling завышен на n строк (row_ceiling(64,4,0)=22 вместо 18); kb=0 тест не покрывает. Fix:
`const int k = std::max(0, kb);` + `EXPECT(lkb::row_ceiling(64, 4, 0) == 18);`.

### N4. Оба новых заголовка не включены движком — тесты проверяют копии
`step_budget.h:11` («The engine includes this header from flash.h ... one definition») — не так: `flash.h` его не
включает, `MAXM`/`kMaxStepOut` — независимые литералы (`flash.h:151`/`:153`), `flashstep::kRows/kStride` с ними ничем
не связаны; `flash_ycond.h:9-13` — то же. Fix: `#include` обоих в движок (см. B1) +
`static_assert(flashstep::kRows == MAXM && flashstep::kStride == kMaxStepOut);`.

### N5. Тестовые дыры
`lkb::seg_rows` (`lk_budget.h:70`) не покрыта ничем, хотя задаёт `rows/lim` каждого шага в shipped-пути
(`flash_pp.cpp:1140`, `:1188`). Нет теста EVROWS-блока: `sum(currows) <= MAXM`, пропуск односегментной группы
(`:1155`), `rem=1` → `k+1` строк и `lim=0`, короткий `b.rem` не растит строки, порядок water-fill при равных value.
Fix: CPU-тест `seg_rows` + `alloc_rows` и быстрый ppb-arm с `FLASH_PP_LOOKUP=1 FLASH_PPB_EVROWS=1`.

### N6. `CHECK` внутри цикла коммита слотов оставляет движок полуобновлённым
`flash_capi.cpp:7998`: `CHECK(toks[j].size() <= kMaxStepOut, ...)` стоит после того, как слоты `0..j-1` уже
обновили `q.hist/q.pending/count_step`. Если сработает, часть слотов закоммичена, часть нет, исключение уйдёт
наверх — рассинхрон истории сервера и движка. Fix: сначала валидация всех `toks[j]`, потом коммит (или `fault()`).

### N7. `b.lim` стал write-only — вместе с ним потерян лимит `fcap`/`conlim` на pipeline-пути
`flash_pp.h:239` пишется в `flash_pp.cpp:1015`, `:1282` и нигде не читается: `seg_rows` пересчитывает lim как
`min(rows-1, rem-1)`, т.е. может только увеличить его относительно плана вызывающего (`brows`/`fcap`/`conlim`).
Constrained-слоты на этот путь не попадают (`conb` требует `!e->ppb`), forced (`q.fz`) — без явного исключения.
Fix: `g.curlim[i] = std::min(sr.lim, b.lim);` в `:1188-1191`.

### N8. Мелочи
`flash.cu:9174`: `k_argmax_conf_final<<<1, m > 32 ? 64 : 32, ...>>>` — единственное ядро с blockDim от m; проще
`MAXM`. `flash.cu:2663-2676`: `static char done[64]` — неатомарная защёлка, ставится до `cudaFuncSetAttribute`,
возврат которого не проверяется (отказ opt-in → «invalid argument» на 64 KiB smem). `flash.h:120`: нет
`static_assert(IDX_TAIL >= 4 + MAXP)` при `IDX_TAIL=128`. `flash_batch.cuh:332-335`: `if (a > kMaxStepOut - 1)`
недостижим (`kl <= rows-1 <= 63`) — мёртвый код.

## Чистые категории
* Память: всё выведено из MAXM/MAXP — `vtok_`=MAXM ints (пик `vtok[63]`), `SPEC_ROW=MAXM+7`, `cpairs_=MAXM*16`,
  `cpairs_all_=ngpu*MAXM*16`, `EM_WORDS/EM_DFLK`, `kLkWords=65 >= 1+lk_lmax_`, `svt_=ns*(MAXM+1)`,
  `bem_=MAXM*(MAXM+2)`, `nfr_h_=MAXM`. Литеральных 32-размерных row-буферов в flash нет.
* smem: `dn_g_smem` = 8*MAXM*16*8 = 64 KiB < 99 KiB sm_86; opt-in перечислен для всех инстанцируемых пар
  WF 0/1/4/5 × FX и ставится в `alloc_full` уже на нужном устройстве (`flash.cu:3041` → `:3345`).
* 32-битные маски: все потребители `nf` переведены на 64 бита (`nf_check`/`take_nf`/`put_nf`, `bapply`,
  `srv_decode`, `bg_task`, FE-drain) — остатков `unsigned` нет.
* API/ABI: stride 64 и «n <= 32» (`server/qe_capi.h:98`) не тронуты, `kMaxSlots` осознанно 32 (`flash.h:160`);
  граф-ключи включают nseg/k/m, поэтому m-зависимый blockDim корректен.
* Голодание/короткие бюджеты/группа из одного сегмента: односегментная пропускается (`flash_pp.cpp:1155`),
  `seg_rows` зажимает по `rem` и `k+1`, `alloc_rows` даёт каждому base и режет по своему match (фаззил:
  `out[i] >= kb+1`, `out[i] <= min(1+match, ceiling)`, `sum <= maxm` при `n*base <= maxm`).

## Вердикт
Не апрувлю: B1 — тихо неверный prefill при настройке нового env-флага (гвард написан и не подключён),
B2 — abort сервера на документированных конфигурациях, хотя ядра генеричны по NT. R1/R2 — закрыть до мержа
или явно ограничить (`nr` по фактическим строкам; квантование строк под графы).
