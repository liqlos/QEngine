# REVIEW: FLASH_LK_AIMD (адаптивная ширина long lookup) в brows()

Снимок: src/flash/flash_capi.cpp sha256 3fde36886295f270b8a665e8d6ce56da1b0735313c4beb0cad868fb685aa18bf, mtime 2026-12-13 23:34:40 +0100; src/lk_budget.h 0b3251a7..., tests/lk_budget_unit.cpp 85d1404c.... Файл правился во время ревью (23:29 -> 23:34; в промежуточном снимке в brows была лишняя закрывающая скобка, к 23:34 её уже нет), поэтому все номера строк — по снимку 23:34. Только чтение: grep/sed/nl, g++ -std=c++17 -fsyntax-only -I src tests/lk_budget_unit.cpp (OK); движок не собирался и не запускался, docker/GPU не трогал.

## Что проверено

- brows() целиком (8232-8280): ранний выход (8244), порядок операций, ранний возврат kb + 1.
- Оба места записи сигнала: 8093-8096 (pp, srv_decode) и 8203-8208 (TP, bapply). grep по blk_last/blk_full даёт только эти четыре строки записи и два чтения (8260, 8274) — третьего писателя нет.
- Персистентный pp-путь: ppb_apply (804-838), условие входа (7932-7934), вызов brows (7962-7976), ppb_step целиком (7899-8121).
- Одиночный путь: qe_spec_step (7616-7643); выбор сервера step/step_batch (server/app.py:3321-3342, 3366).
- Сбросы истории: q.blk = 0 (7969, 8067, 8464, 8507), hist.clear (6788), bhist = -1 (6802, 7604, 8880, 9233), поля Slot (517-519).
- lkb: cap (lk_budget.h:72-80), draft_rows (82-89), fit (171-181), aimd_width (99-113); тест tests/lk_budget_unit.cpp:235-271 и CMake-цель (CMakeLists.txt:181).
- Бенч: bench/w64/aimd.sh (FLASH_PAR=pp в строке 8, FLASH_LK_AIMD=1 в 29 и 35) и bench/w64/results/aimd_c_*.json (lkstats, SpecDecoding, eval time).

## Находки

### Ответы по пунктам 1-5 (кратко)

1. Сигналы верны только на TP-пути bapply. На pp srv_decode lkrows — это длина match, а не число проверенных rows (8084); запись идёт только под if (lkrows) и без сброса (8093-8096). На персистентном pp-пути (по умолчанию при FLASH_PAR=pp) ppb_apply вообще не пишет blk_last/blk_full (804-838). Настоящий одиночный шаг (spec_step_impl) brows не вызывает, поля не обновляет. Stale-случай есть: pp srv после пропущенного/урезанного шага и после сброса истории (Р-1, Р-2).
2. Композиция: AIMD только сужает (8261 if (L > w) L = w), затем cap (8267-8270), затем draft_rows с l0cap/room/квантом (8273-8276), затем if (L <= kb) return kb + 1 (8277). Ни один следующий шаг не поднимает L, поэтому «удвоить past wmax» невозможно; но L <= kb возможен (пол/дефолт/кап <= kb или квантование) — тогда long lookup выключается; квант может опустить пол ниже wmin; L0-рампа может держать L ниже wmin.
3. Stateless: поля per-slot, два слота независимы. Но сброс истории не чистит blk_last/blk_full, поэтому новый диалог/trim наследует ширину прошлого (pp srv). «Схлопнуться в пол и не восстановиться»: на pp srv — да, при регулярном урезании сегмента fit'ом (full-at-kb -> w = 8); на pp persistent — ширина постоянна (wdef), адаптации нет; на TP — восстанавливается (сброс в 0 -> wdef).
4. Границы env: парсинг безопасен (env_int -> warning + default; wmin = max(1,..), wmax = max(wmin, min(63,..)), wdef в [wmin,wmax]; helper клампит last/wdef и не переполняет 2*L). Опасность семантическая: пол/дефолт/кап <= kb молча выключают long lookup; wdef = 0 -> 1; wmin = INT_MAX безвреден (кламп не срабатывает). Менять: поднимать пол над kb с учётом кванта и предупреждать.
5. Юнит-тест: чистая функция уже вынесена (lkb::aimd_width) и покрыта (14 кейсов + property-цикл) — правильный рефакторинг, оставить. Но тест не покрывает проводку сигнала и call-site (kb, квант, L0) — а именно там баги. Добавить два маленьких чистых теста (ниже).

### Б-1 (блокер). На pp-пути, которым измеряли, сигналы не пишутся вообще: политика вырождается в константу

Путь по умолчанию для FLASH_PAR=pp: FLASH_PPB_PERSIST default 1 (7932), и при пустом списке префиллов шаги идут через ppb_apply:

    7932    static const bool persist_env = env_int("FLASH_PPB_PERSIST", 1) != 0;
    7933    static const bool persist = persist_env;
    7934    if (persist && e->pfs.empty()) {

В этом пути rows считаются из brows (7969-7976), т.е. AIMD применяется, но применяющий шаг пишет только q.blk:

    836            // [pp-lookup] the devices appended these steps' tokens to the slot's batched history ...
    837            q.bhist = q.bhist >= 0 ? q.bhist + (int)t.toks.size() : -1;
    838            q.blk = t.blks.empty() ? 0 : t.blks.back();  // the long lookup drafts its last step found for the next one

blk_last/blk_full здесь не трогаются. Единственные записи — 8094-8095 и 8207-8208, обе в других путях. Следствие: в ppb_apply blk_last == 0 всегда, aimd_width(0, ...) возвращает wdef, и ширина постоянна. В снимке 23:29 (без wdef, «первый шаг = максимум») это была константа wmax = 48; в текущем снимке (wdef = 16) будет константа 16.

Это видно в записанном прогоне. bench/w64/aimd.sh ставит FLASH_PAR=pp (строка 8) и FLASH_LK_AIMD=1 (29), FLASH_PPB_PERSIST не переопределяет. В bench/w64/results/aimd_c_aimd.json:

- eval time 667.22 ms / 300 tokens = 449.63 tok/s; рядом aimd_c_w16 = 796.43, aimd_c_w32 = 525.35, aimd_c_off = 332.64 tok/s;
- окна lkstats: offered на lookup-шаг = 48 (offered=96 при lookup_share=0.250 = 2 шага; offered=192 при 4 шагах), затем 34, 45.3, 48, 33.7 — это min(match, 48) с округлением к FLASH_BLK_Q, а не реакция на accept rate;
- accept_rate 0.222-0.344 (шаг не полный) ни разу не уменьшает offered следующего окна: после окна с offered=136/3 и accept_rate=0.235 идёт окно с offered=144/3 (48 на шаг), а не 24.

Значит записанный aimd-прогон — это фикс. W48 без обратной связи, и он же воспроизводит провал из комментария helper'а («a cold start at wmax = 48 measured 415 tok/s against 679 at a fixed 16»): 449 против 796. Числа не подтверждают адаптивность; после текущей правки (wdef = 16) тот же путь даст фикс. W16: на холодном фикстуре это будет похоже на W16, на тёплом — тоже W16, без выигрыша от адаптации. Fix: в ppb_apply обновлять сигнал по последнему шагу take (и обнулять на шагах без lookup), пересобрать образ, перезапустить aimd.sh; текущие aimd_*.json не считать валидацией политики.

### Р-1 (риск). pp srv_decode: lkrows — это match, а не проверенные rows; сигнал не сбрасывается, урезанный шаг пишется как full-at-kb

    8084        const bool lkrows = pplk && kb > 0 && lkm[j] > kb;  // verified more rows than k + 1: a lookup step
    ...
    8092            q.count_step(lkrows, lims[j], m);
    8093            if (lkrows) {  // (as the TP batched path: FLASH_BLK_L0 grows the next step's rows from these)
    8094                q.blk_last = lims[j];
    8095                q.blk_full = m - 1 >= lims[j];
    8096            }

Комментарий в 8084 обещает «verified more rows than k+1», но условие — lkm[j] > kb, т.е. длина match. Match может быть длинным на шаге, где rows ещё kb+1 (q.blk прошлого шага был <= kb). Тогда blk_last = lims = kb, blk_full = true (m-1 = kb), и следующий aimd_width(kb, true, ...) даёт max(wmin, 2*kb) — при kb = 2 это пол 8, а не wdef 16. То есть первый длинный шаг после холодного старта на pp начинается с 8, а не с 16.

Второй эффект: если brows_fit урезал сегмент до kb+1 (lims[j] = min(lims[j], rows[j]-1), lk_budget.h:171-181), шаг с длинным match всё равно считается lookup (по match), blk_last = kb, full = true. Полностью принятый, но урезанный шаг диктует следующую ширину 2*kb, т.е. падение 48 -> 8; пока бюджет строк режет сегменты, ширина может залипнуть на 8.

Третий: сброса вне if (lkrows) нет, поэтому после пропущенного шага (q.blk <= kb, nolk, bhist mismatch) в полях остаётся сигнал давнего шага; следующий длинный шаг реагирует на позапрошлый.

Для сравнения TP-путь делает это правильно (по фактическим rows и со сбросом):

    8203        // [q35-lookup] a segment with more rows than k + 1 verified long lookup drafts (counted as lookup)
    8204        const bool lkrows = q.fz.empty() && e->W[0]->batch_row0(j + 1) - e->W[0]->batch_row0(j) > kb + 1;
    ...
    8207        q.blk_last = lkrows ? glim[j] : 0;
    8208        q.blk_full = lkrows && m - 1 >= glim[j];

Fix: на pp-пути lkrows = lkm[j] > kb && lims[j] > kb (или rows[j] > kb + 1) и записывать blk_last = lkrows ? lims[j] : 0; blk_full = lkrows && ... без if; лучше — одна функция на оба пути (см. тест).

### Р-2 (риск). Сигналы не сбрасываются при смене истории: новый диалог/trim наследует ширину прошлого

Поля обнуляются только конструктором Slot (517-519). Все сбросы истории трогают q.blk/bhist, но не blk_last/blk_full:

    6788            e->sl[y].hist.clear();
    6802        q.bhist = -1;
    7969                q.blk = 0;  // a fresh history invalidates the match the rows are sized from
    8067            q.blk = 0;  // [pp-lookup] a fresh history invalidates the match the next step would size its rows from
    8507            q.blk = 0;  // a fresh history invalidates the match the rows were sized from

(полный список: 7969, 8067, 8507, 8464; hist.clear 6788; bhist = -1 6802, 7604, 8880, 9233). На pp srv-пути первая же длинная ветка нового диалога увидит blk_last прошлого (например, 48/full) и начнёт с 48 (или с 2*last), обходя wdef = 16 — это ровно тот холодный режим, от которого helper защищает. На TP-пути поля сбросятся на следующем не-lookup шаге (8207, ветка : 0), т.е. с задержкой в один шаг, но не сразу. Fix: blk_reset(q) (blk = 0, blk_last = 0, blk_full = false) во всех перечисленных местах, особенно в acquire_slot/trim (6788-6802, 9233).

### Р-3 (риск). Пол/дефолт/кап не подняты над kb и не выровнены по FLASH_BLK_Q — long lookup молча выключается

    8256    static const int wmin = std::max(1, env_int("FLASH_LK_WMIN", 8));
    8257    static const int wmax = std::max(wmin, std::min(MAXP - 1, env_int("FLASH_LK_WMAX", 48)));
    8258    static const int wdef = std::max(wmin, std::min(wmax, env_int("FLASH_LK_WDEF", 16)));
    ...
    8273    static const int lq = std::max(1, env_int("FLASH_BLK_Q", 4));
    8276    L = lkb::draft_rows(L, kb, INT_MAX, room, l0cap, lq);
    8277    if (L <= kb) return kb + 1;

draft_rows округляет L вниз к кратному q и возвращает kb, если L <= kb (lk_budget.h:82-89); затем 8277 отдаёт kb+1. Примеры, когда AIMD выключает long lookup: kb = 8 при wmin = 8 (L = 8 = kb); kb = 16 при wdef = 16; wmin = 9..11, q = 4, kb = 8 (9/4*4 = 8); FLASH_LK_WMAX <= kb (кап всегда ниже kb). При дефолтном kb = 2..5 и q = 4 пол 8 > kb, поэтому дефолт безопасен, но конфиг с k >= 8 / WMAX <= k тихо отключает функцию.

env-парсинг сам по себе безопасен: env_int при мусоре пишет warning и берёт default (src/env.h:55-63); 0/отрицательный wmin -> 1; wmax < wmin -> wmin; wmax > 63 -> 63; wdef < wmin -> wmin, > wmax -> wmax. helper не переполняет int: 2*L только после проверки L > hi / 2 ? hi : ... (lk_budget.h:110). Опасность не в UB, а в тихом отключении.

Fix: на call-site (до вызова) const int q = lq; const int lo = std::max(wmin, ((kb + 1 + q - 1) / q) * q); const int hi = std::max(wmax, lo); const int def = std::min(hi, std::max(lo, wdef)); — и передавать lo/hi/def в aimd_width; lq объявлен ниже (8273), его нужно поднять выше блока AIMD. Плюс один warning в stderr, если env ниже kb (wmax <= kb, wdef <= kb, wmin + q <= kb+1). Альтернатива — в draft_rows при включённом AIMD округлять вверх, но это меняет число графов (комментарий 8271-8272), поэтому лучше поднять пол.

### З-1 (замечание). Комментарий противоречит коду: «starts at the maximum» vs wdef = 16

    8252    // and the first long step of a run starts at the maximum. The window only ever narrows the match: the plan

Но код и helper используют wdef (8258, 8260), а helper-комментарий прямо объясняет, почему максимум плох (415 vs 679, lk_budget.h:99-105). Тест ждёт wdef (tests/lk_budget_unit.cpp:239-240). Fix: переписать блок комментария (wdef, FLASH_LK_WDEF, ссылка на lkb::aimd_width); сейчас комментарий вводит оператора в заблуждение.

### З-2 (замечание). Сигнал слишком грубый: (offered, bool all-accepted), хотя accepted = m-1 уже есть

В обеих точках записи доступно m - 1 (сколько драфтов реально принято), но сохраняется только булев blk_full и offered. 47/48 и 1/48 обрабатываются одинаково (halve), а на полном шаге ширина удваивается от offered, а не от accepted. Для политики «follow the acceptance the slot actually saw» это потеря информации бесплатно: blk_acc = m-1 в те же 4 байта (вместо bool), и правило можно сделать пропорциональным (например, w = clamp(accepted + 1, wmin, 2*offered)). Как минимум заменить bool на счётчик и оставить AIMD — тогда видно, насколько шаг был полон. Не блокер: текущее правило консервативно, но именно оно даёт провал 48 -> 8 на 47/48.

### З-3 (замечание). L0-рампа и AIMD: два удвоения, floor не гарантирован

    8246    static const int l0 = env_int("FLASH_BLK_L0", 0);
    8274    const int l0cap = l0 > 0 ? (q.blk_full ? std::max(l0, 2 * q.blk_last) : l0) : 0;
    8276    L = lkb::draft_rows(L, kb, INT_MAX, room, l0cap, lq);

При FLASH_BLK_L0 > 0 первый длинный шаг получает min(wdef, l0) (L0-кап), а не wdef; на частичном шаге l0cap = l0 может держать L ниже wmin (wmin = 8, l0 = 4 -> 4). «Удвоить past wmax» невозможно (L уже <= w, l0cap входит как min), но эффективный пол = min(wmin, l0), и две политики дублируют одно и то же удвоение. Fix: либо не включать AIMD при l0 > 0, либо считать l0cap после AIMD и документировать, что при l0 > 0 пол = min(wmin, l0).

### З-4 (замечание). Одиночный шаг не проходит через brows: цель «холодный одиночный запрос» вне политики на TP

    7616    int qe_spec_step(void* p, int* out) {
    ...
    7640        if (e->ppb) {  // mode B: the bound slot as a batch of one (batched steps through the stages)
    7641            const int s = e->cs;
    7642            int c = 0;
    7643            qe_step_batch(p, &s, 1, out, &c);

и сервер: server/app.py:3321 elif len(others) == 1 ..., 3332 toks = e.step(), 3366 res = e.step_batch(...). На 2-карточном дефолте (PP_PREFILL, e->ppb == nullptr) одиночная последовательность идёт в spec_step_impl, где brows не вызывается и поля не обновляются; AIMD включается только на батче из >= 2 последовательностей. На pp одиночный запрос в brows попадает (через qe_step_batch n = 1), но там сигналов нет (Б-1) или они неверны (Р-1). Итог: кейс из комментария («cold single request peaks at W16») текущей проводкой не покрыт ни на одном рабочем пути. Fix: либо подключить политику к next_step/lk_next одиночного пути, либо явно написать, что AIMD — только для batched, и мерить на TP при n >= 2.

### З-5 (замечание). fault и take из нескольких шагов

if (q.fault) { cnt[i] = 0; continue; } (8083, 8188) оставляет сигналы от прошлого шага; в pp persistent один bg_take может содержать до FLASH_PPB_AHEAD шагов (7938, default 4), а сигнал обновится только по последнему — реакция задерживается до 4 шагов, и все они уже запущены со старой шириной. Не ошибка, но при записи «по последнему шагу take» это надо явно указать в комментарии/метрике.

## Проверено и в порядке

- Клэмп только сужает: 8261 if (L > w) L = w; — не изобретает драфтов, которых нет в match.
- Порядок и композиция: AIMD (8259-8262) -> lkb::cap (8267-8270) -> lkb::draft_rows с l0cap/room/квантом (8273-8276) -> if (L <= kb) return kb + 1 (8277). cap возвращает >= kb и только уменьшает (lk_budget.h:72-80); draft_rows только уменьшает/округляет вниз; ни один шаг не поднимает L, поэтому ширина никогда не превысит w (и wmax) и не превысит match.
- Границы: wmax <= MAXP-1 = 63, rows = 1 + L <= 64 = MAXM (flash.h:172/248); q.blk_last <= 63, 2*blk_last <= 126; helper защищён от переполнения (L > hi / 2 ? hi : ...); wmin = INT_MAX / wmax = INT_MAX не ломают (w > L, кламп не срабатывает), хотя и выключают политику — это та же семантика, что в Р-3.
- aimd_width корректен: lo >= 1, hi >= lo, last и wdef клампятся, монотонен по last; property-цикл в тесте (235-271) проходит по логике; g++ -fsyntax-only теста — OK. В текущем снимке brows вызывает именно helper (8260), а не дублирует формулу (в снимке 23:29 дубль был — тест его не покрывал).
- Stateless per-slot: blk/blk_last/blk_full — поля Slot (517-519), не глобальные; два слота в одном батче не влияют друг на друга; статические только env-константы (8255-8258). При aimd = 0 (дефолт) блок не выполняется.
- Ранние выходы: forced-сегмент (8234-8242), q.blk <= kb, blk_hi <= 0, nolk, bhist mismatch (8244) — политика не вмешивается; aimd не может включить lookup там, где его не было.
- blk_full = true при blk_last = 0 helper трактует как wdef (проверка L == 0 идёт первой, lk_budget.h:109), а не как пол — старый inline вернул бы wmin; это исправлено.
- TP bapply: lkrows по фактическим rows, сброс : 0, blk_last = glim (фактический лимит после cap/fit/кванта) — на этом пути пара сигналов достаточна и достоверна (при n >= 2 и TP).
- q.blk и q.bhist проверяются до AIMD (8244), поэтому устаревший q.blk не влияет (кроме случая Р-1/Р-2, где устарели сами blk_last/blk_full).

## Предлагаемый юнит-тест

Чистая функция уже есть: lk_budget.h:106, тест tests/lk_budget_unit.cpp:235-271, CMake-цель CMakeLists.txt:181. Рефакторинг worth it — да, оставить. Но он закрепляет только формулу; найденные баги — в проводке сигнала и в параметрах call-site (kb, квант, L0). Тест был бы зелёным и тогда, когда brows helper не вызывает (снимок 23:29).

Минимальный тест 1 — правило сигнала. Вынести чистую функцию, общую для обоих сеттеров:

    // rows: rows verified this step (batch_row0 delta / rows[j]), lim: accept limit, m: tokens returned, kb: k
    inline void aimd_after_step(int rows, int lim, int m, int kb, int& last, bool& full) {
        const bool looked_up = rows > kb + 1;          // a real long-lookup step
        last = looked_up ? lim : 0;                    // 0 = no signal: the policy restarts at wdef
        full = looked_up && m - 1 >= lim;
    }

Таблица (kb = 2):

    rows | lim | m    | last | full  | смысл
    kb+1 | kb  | kb+1 | 0    | false | lookup не запускался (сброс)
    kb+1 | kb  | kb+1 | 0    | false | сегмент урезан fit'ом; сейчас pp даёт {2,true} — тест ловит Р-1
    40   | 16  | 17   | 16   | true  | полный приём
    40   | 16  | 10   | 16   | false | частичный
    40   | 16  | 1    | 16   | false | принят только pending (m-1 = 0)
    3    | 2   | 3    | 0    | false | match длинный, rows нет
    property: last == 0 || last == lim; full => last > 0 && m-1 >= last.

Минимальный тест 2 — композиция (после фикса Р-3). Чистая aimd_rows(kb, last, full, wmin, wmax, wdef, q, room, l0) = draft_rows(aimd_width(...), kb, INT_MAX, room, l0cap, q) и таблица:

    kb | last | full  | wmin/wmax/wdef | q | L  | комментарий
    2  | 0    | false | 8/48/16        | 4 | 16 | первый шаг
    2  | 16   | true  | 8/48/16        | 4 | 32 | удвоение
    2  | 24   | true  | 8/48/16        | 4 | 48 | кап
    2  | 32   | false | 8/48/16        | 4 | 16 | половина
    2  | 63   | false | 8/16/16        | 4 | 8  | не выше wmax
    8  | 0    | false | 8/48/16        | 4 | 20 | пол поднят над kb и выровнен по q (после фикса)
    16 | 0    | false | 8/48/16        | 4 | 20 | то же для kb = 16
    2  | 0    | false | 0/0/0          | 4 | 4  | мусорный env -> минимум > kb
    property: L > kb, L <= MAXM-1, L <= wmax, и L не зависит от порядка вызовов.

Оговорка: 20 в строках kb = 8/16 — это контракт после фикса (наименьшее кратное q выше kb); сегодня там 16/16 (= kb) и long lookup выключен, т.е. тест должен кодировать исправленное поведение, а не текущий баг. Ещё один дешёвый тест — общий aimd_after_step для bapply и ppb_apply: это ровно класс багов Б-1/Р-1, и он ловится без бенча.
