# EVROWS2: цена отказанной строки в бюджете строк PP

**Дата:** 2026-12-14 (снимок 03:15 UTC). **Дерево:** `/home/aleksei/Projects/homelab/ai/qengine`, HEAD `4d21ec6` (2026-12-14 03:54 +01:00); хеши трёх патчимых файлов не менялись с 03:11.
**Статус:** патч-предложение. `src/` не изменялся; патч собран и прогнан на копии в `/tmp/ev2` (g++ 15.3.0), см. §3.6.
**Флаг:** `FLASH_PPB_EVDROP=<float λ>`, по умолчанию `0.0` — сегодняшний `alloc_rows` без изменений.
**Патч:** [`docs/EVROWS2.patch`](EVROWS2.patch) — реальный unified diff (3 файла, по одному хунку на файл); `patch -p1 --dry-run` чистый, после применения `lk_budget_unit` зелёный. §3 ниже — спецификация и полный код для ревью.

Снимок кода, к которому привязан патч (дерево правится параллельно: `FLASH_PPB_EVROWS` уже включён по умолчанию, `row_ceiling` считает `n·(kb+1)+14`; перед применением сверить хеши):

| файл | sha256 | строк |
|---|---|---|
| `src/lk_budget.h` | `56811bef8d24…` | 351 |
| `src/flash/flash_pp.cpp` | `27d42dd1e242…` | 2226 |
| `src/flash/flash_pp.h` | `3b1e6f13314b…` | — |
| `tests/lk_budget_unit.cpp` | `9f93696de846…` | 613 |

## 0. Ответ в пяти строках

1. **Формула:** `EV_i(d) = p_accept_i(d)·g − λ·c_row`, где `p_accept_i(d)=S_i(d)` — вероятность, что цепочка сегмента i дойдёт до драфта d, оценённая по его же истории `b.steps/b.lims` (Kaplan-Meier + Beta(1,1) + pooled prior + монотонность); `g=1` принятый токен на строку; `c_row = 0.56 мс/строка × (Â/T̂)` — полный проход стадии одной строкой в принятых токенах. Внутренний максимум там, где `S_i(d) = λ·c_row`; λ=1 — точное маргинальное условие (KKT) на линейной модели шага, λ=0 — сегодняшний план.
2. **Флаг:** `FLASH_PPB_EVDROP=<float λ>` (читается один раз, `env_double`), default `0.0` = вызов старого `alloc_rows` байт-в-байт; λ безразмерный, рекомендуемый первый арм — **0.6** (0.1 ниже пола сглаживания и, вероятно, инертен; 0.6 на 40 % недопенивает точное λ=1 и всё же режет заведомо мёртвый хвост).
3. **Патч:** `src/lk_budget.h` +120/−0 (две чистые функции `ev_surv_tables`, `alloc_rows_ev`; `alloc_rows` не тронут), `src/flash/flash_pp.cpp` +25/−0 (ветка по флагу в `bg_task`, stage 0), `tests/lk_budget_unit.cpp` +94/−0; итого **+239/−0, три файла**, готовый diff — `docs/EVROWS2.patch`, без новых зависимостей и без изменения поведения при λ=0.
4. **Измерение:** `abrun.sh`, образ `qengine:w64-ev2`, армы `ev1` (λ=0) vs `ev2_010/030/060` (λ=0.1/0.3/0.6), c=4, edit+repeat, 3 повтора в рандомизированном полноблочном порядке, метрика `agg_tok_s` edit/c4 + паритет `parity.py` 4/4; **stop rule: ни один арм не >1.05× `ev1` → остановиться, оставить default 0**.
5. **Ожидание:** +0…10 % сверх сегодняшних +22.6 % (`PLAN-STATUS.md` P4); при n=3 MDE ≈15 % (σ=5 %), поэтому правило 1.05× — это скрин, а не доказательство: любой перевес >1.05× подтверждается ещё 3 повторами до дефолта.

## 1. Новое доказательство: leyten/shard

Репозиторий [leyten/shard](https://github.com/leyten/shard) — Apache-2.0, `pushed_at` 2026-10-28, 474 звезды на 2026-12-14. Это работающий движок PP-инференса через WAN; нужное нам доказательство — в [docs/V4_PIPELINE_EFFICIENCY.md](https://github.com/leyten/shard/blob/master/docs/V4_PIPELINE_EFFICIENCY.md) и [docs/V4_FLASH_ENGINE.md](https://github.com/leyten/shard/blob/master/docs/V4_FLASH_ENGINE.md), модель — `phase0/v4_pipe_sim.py` (pure-stdlib DES), калибровка/валидация — `research/v4_fill_sim.py`.

Что там измерено (цитаты):

* `stale_replies 51` против `accepted 33` на глубине 8 — **46–54 % каждого посчитанного кадра выбрасывается**.
* На рабочей глубине 16: `frames computed per token 2.06`, `of the frames computed, discarded 54 %`; bottleneck-стадия занята **91 %** времени, `unsent_frames 0`.
* DES валидирован на двух непересекающихся наборах данных: RMS **7.1 %** по семи throughput-точкам, худший остаток 15.2 % по `stale_replies`, 2.8 % по in-flight depth.
* Оптимум ширины **внутренний**: block 8 (cap 9), не 5 и не 10; «forcing the pipe to 99.6 % of its cap halves throughput» (30.5 → 14.1 tok/s), потому что добавленные кадры спекулируют на истории, которую ring не принимает.
* Их формула: `throughput = (tokens/frames) × min(1/τ_max, depth/RTT)`; на глубине 16 упираются в `1/τ_max`, и двигать можно только `τ_max` и долю мусора.

Экономика в одном предложении: **отказ кадра оплачивает полный проход стадии**, поэтому «спекулировать меньше» и «держать bottleneck сытым» — одно решение, и у него есть внутренний максимум.

Перенос на нас — только структура, не константы: у них кадр — спекулятивный chunk на WAN-ring, у нас строка — верифицируемый драфт одного шага на двух локальных картах. Наш аналог «полного прохода стадии» — измеренная цена строки (`0.56 мс` lookup-строки в том же проходе; `10.71 + 0.424·rows` мс на шаг), «in-flight depth» — `FLASH_PPB_AHEAD=4`, но каскада отмены у нас нет (см. §2.5), поэтому переносится **теневая цена занятости стадии**, а не множитель глубины.

### 1.1 Что уже измерено у нас

* EVROWS сегодня: **945.3 против 770.9** agg tok/s (**+22.6 %**, 95 % CI разницы [159.7, 174.8], Welch p<0.0001, n=3+3, c=4, edit, паритет 4/4) — `docs/REFS.md` §4, JSON `bench/w64/results/e2r_*` (средние посчитаны по `groups[].agg_tok_s`: eva4 945.3, l16 770.9, eva2 938.2).
* Цена шага: `10.71 + 0.424·rows` мс (R²=0.93, 8 точек, фактические строки 2…23.5) — `docs/BENCH.md` §4. Калиброванная версия: `6.66 + 1.27·k_mtp + 0.56·(rows−1−k_mtp)`: MTP-строка 1.27 мс, lookup-строка 0.56 мс. Добавляемая `alloc_rows` строка — всегда lookup-строка, поэтому в `c_row` берём **0.56 мс**, а 0.424 — только для `T̂` шага.
* Колено: 17 строк → 12.48 принятых (+0.678/строку), 33 строки → 7.91 (−0.285/строку); порог окупаемости `b·acc/t_step` — **0.41 ток/строку** при b=0.56 (17 строк, c=1) — `docs/BENCH.md` §4.
* Текущая аллокация в дереве: `EVROWS=1` по умолчанию (`flash_pp.cpp:1186`), `row_ceiling(64,2,2)=20` на сегмент (`lk_budget.h:166`), база `kb+1=3`; при 2 сегментах в запуске сегодня планируется до 40 строк (демо §3.6). **Замечание:** комментарий `row_ceiling` считает 20 строк на *запуск* (`n·(kb+1)+14`), а вызов передаёт его как *per-segment* ceiling — при n=2 план может дойти до 40. Это отдельный вопрос, EVROWS2 его не чинит и не зависит от него (см. §5.4).

## 2. Модель

### 2.1 Почему у сегодняшнего alloc_rows нет внутреннего максимума

`alloc_rows` даёт каждому сегменту вес `w_i` (ожидаемые драфты: 32/16 по последнему приёму), делит slack пропорционально и добивает water-fill по `w_i/rows_i`. Ценность линейна по строкам, поэтому единственный тормоз — `room_i = min(1+match_i, ceiling) − base`: пока match длинный, план упирается в ceiling, а не в экономику. Члена «строка занимает время стадии, даже если её отвергли» нет — ровно того, который shard измеряет как 54 % мусора.

### 2.2 Вывод внутреннего максимума

Обозначим `R_i` — строки сегмента i, `S_i(d)` — вероятность, что цепочка дойдёт до драфта d (при добавлении строки номер драфта `d = R_i`: 1 якорь + d драфтов), `A(R) = Σ_i Σ_{d=1}^{R_i−1} S_i(d)` — ожидаемые принятые токены запуска, `T(R) = t0 + β·ΣR` — время шага (t0=10.71 мс, β=0.424 мс/строку — средняя цена; производная по добавляемой lookup-строке берёт её собственную цену β_row=0.56 мс).

```
Θ(R) = A(R) / T(R)
∂Θ/∂R_i = [ S_i(R_i)·T − A·β_row ] / T²
внутренний максимум: S_i(R_i) = β_row·A/T = β_row·R̂,   R̂ = A/T — текущая скорость (ток/мс)
```

При c=4: `R̂ ≈ 0.97 ток/мс` (ВЫВЕДЕНО: 945 agg tok/s при ~40 строках/шаг и `T≈27.7` мс; отдельного замера `R̂` нет), `β_row=0.56` → порог **0.54 токена на строку**. При c=1 (17 строк): `R̂≈0.73`, порог **0.41** — совпадает с измеренным 0.41 из `docs/BENCH.md` §4. Это независимая калибровка: модель воспроизводит измеренное колено без подгонки.

### 2.3 Формула, которую реализует патч

```
EV_i(d) = p_accept_i(d) · g − λ · c_row
p_accept_i(d) = S_i(d)                 — Kaplan-Meier по истории сегмента, Q16
g             = 1 принятый токен       — на драфт-строку (якорь обязателен и в базе)
c_row         = 0.56 мс/строка × R̂     — полный проход стадии одной строкой, в принятых токенах
λ             = безразмерный множитель — λ=1 точное маргинальное условие; λ<1 недопенивает
```

Правило: slack раздаётся по одной строке сегменту с максимальным `EV` следующей строки (water-fill вогнутой ценности), пока `EV>0`; сумма может остаться меньше `maxm` — неистраченные строки и есть выигрыш (внутренний максимум). При λ=0 вызывается старый `alloc_rows`.

| термин | что это в движке | единицы | статус |
|---|---|---|---|
| `S_i(d)` | `b.steps[j]−1` (принятые драфты) и `b.lims[j]` (предложено) за последние ≤8 шагов сегмента | вероятность | наблюдаемо, оценка §2.4 |
| `g` | 1 токен на принятую драфт-строку (якорь/pending не двигается) | токен | по построению |
| `c_row` | `0.56 мс × (Â/T̂)`; `Â` = токены последнего шага (≥ `kb+1`), `T̂` = `10.71 + 0.424·Σrows` сегодняшнего плана | токен | ИЗМЕРЕНО (`docs/BENCH.md` §4) |
| `λ` | `FLASH_PPB_EVDROP` | — | предмет A/B |
| `match` / `room` | `blk_got` (`b.blks.back()`), `MAXM`, `row_ceiling`, `MAXP` | строки | наблюдаемо |

### 2.4 Что не наблюдаемо и как оцениваем

| # | не наблюдаемо | оценка / что делаем |
|---|---|---|
| 1 | `S(d)` глубже максимальной предложенной строки | продолжаем последнюю оценку с hazard 1/2 на строку (консервативно); это единственный свободный prior, при успехе армов калибруется отдельным флагом |
| 2 | условный accept по строке внутри шага | знаем только длину принятого префикса; cohort-KM по парам (`A_i`,`L_i`) даёт состоятельную оценку без per-row данных |
| 3 | смещение выбора (широкие планы только на длинном match) | для контрфактикула «дать ещё строку при текущем match» это нужное условие; на короткие match оценку не переносим — room и так ограничен match |
| 4 | нелинейность цены (expert union: dU/dR 7.27→1.05 экспертов/строку) | эмпирический фит 0.56/0.424 её уже усредняет; разделять нечем без счётчика новых экспертов на строку |
| 5 | какая стадия bottleneck и её доля | `FLASH_PPB_PROF=1` даёт `pr_wall_/pr_rows_` по стадиям, но планировщик их не читает; сейчас цена одна на запуск |
| 6 | очередь/отмена впереди-запущенных шагов | в mode B отмены нет (шаги последовательны, история — принятая); в mode A `bdrop()/drain()` выбрасывают шаг, но per-row счётчика нет |
| 7 | `λ` | не наблюдаемо по построению — это и есть предмет A/B |

### 2.5 Где аналогия с shard ломается (и что это значит для патча)

* У shard отказ кадра инвалидирует всё, что в полёте за ним (epoch fence), поэтому цена мусора растёт с глубиной; у нас шаги идут последовательно, следующий шаг читает уже принятую историю — каскада нет, множитель «ahead» в штраф не входит.
* Зато у нас общая стадия на две группы: оплаченная и отвергнутая строка отнимает время у чужой группы. Это и есть `λ·c_row` — теневая цена занятости.
* У shard оптимум ищется по глубине (block), у нас — по строкам каждого сегмента при фиксированном `MAXM`; поэтому EVROWS2 — не «меньше спекулировать», а «перераспределить 64 строки туда, где следующая строка ещё платит».

## 3. Патч

### 3.1 Флаг и семантика

* `FLASH_PPB_EVDROP=<float λ>` — читается один раз в `bg_task` (stage 0) через `env_double`, default `0.0`.
* `λ <= 0` или нет ни одной истории (`sv` всюду −1): `alloc_rows_ev` вызывает `alloc_rows` — сегодняшнее поведение **байт-в-байт**, включая пропорциональную раздачу и water-fill.
* `λ > 0`: база `kb+1` обязательна; slack раздаётся по одной строке сегменту с максимальной `EV` следующей строки; сумма может остаться ниже `maxm` (внутренний максимум).
* Единицы: λ безразмерный; `c_row` считается на запуск как `0.56 мс × Â/T̂`, где `Â` — токены последнего шага (≥ `kb+1`), `T̂` — `10.71 + 0.424·Σrows` сегодняшнего плана EVROWS (операционная точка, а не план вызывающего).
* Новых флагов нет: 10.71/0.424/0.56 — измеренные константы (`docs/BENCH.md` §4), вынесены в комментарий. Валидация `env_double` уже есть (`src/env.h:66`).

### 3.2 `src/lk_budget.h` — вставить после `alloc_rows` (перед закрывающей `}` namespace lkb)

```cpp
// [evrows2] the per-row survival of a segment's rows under the launch's lossy stage: S_i(d) = P(the step's chain
// reaches draft d), i.e. the probability that a row allocated at depth d pays one accepted token. The input is the
// segment's own step history: steps[j] = tokens the j-th step returned (accepted drafts + one anchor row), lims[j] =
// the accept limit it was offered (rows - 1). Kaplan-Meier by cohort: of the steps that offered row d, the share that
// reached it. A segment's counts are blended with the launch's other segments (leave-one-out) so a fresh segment
// inherits a prior instead of nothing; Beta(1,1) smoothing keeps a 1-2 step history from reading exactly 0 or 1.
// Depths past the deepest offered row continue the last estimate at a 1/2 hazard per row (conservative: the match
// cap, 1 + blk_got, is the only other bound the allocator has). Q16 fixed point, no FP: deterministic across
// compilers. sv is [n][ev_max], draft d at sv[i * ev_max + d] for d = 1..ev_max-1; -1 = no evidence anywhere, and
// alloc_rows_ev then keeps today's plan for that segment.
constexpr int ev_max = 64;  // the engine's MAXP: one anchor row + at most 63 drafts

inline void ev_surv_tables(const int* steps, const int* lims, int n, int stride, const int* hist, int kmax, int* sv) {
    if (n <= 0 || !sv || stride <= 0 || kmax <= 0) return;
    if (kmax > ev_max - 1) kmax = ev_max - 1;
    const int W = kmax + 1;
    std::vector<int> num((size_t)n * W, 0), den((size_t)n * W, 0);
    for (int i = 0; i < n; i++) {
        const int h = std::max(0, std::min(hist ? hist[i] : 0, stride));
        for (int j = 0; j < h; j++) {
            const int L = std::max(0, lims[(size_t)i * stride + j]);
            const int A = std::max(0, std::min(L, steps[(size_t)i * stride + j] - 1));
            const int top = std::min(L, kmax);
            for (int d = 1; d <= top; d++) {
                den[(size_t)i * W + d]++;
                if (A >= d) num[(size_t)i * W + d]++;
            }
        }
    }
    std::vector<int> prev((size_t)n, -1);  // survival is non-increasing: a cohort ratio of a small sample is not
    for (int d = 1; d <= kmax; d++) {
        long long pn = 0, pd = 0;
        for (int i = 0; i < n; i++) pn += num[(size_t)i * W + d], pd += den[(size_t)i * W + d];
        for (int i = 0; i < n; i++) {
            const long long ni = num[(size_t)i * W + d], di = den[(size_t)i * W + d];
            const long long on = pn - ni, od = pd - di;  // the other segments: a prior, never this segment twice
            long long s = -1;
            if (di > 0 && od > 0) {
                const long long so = ((on + 1) << 16) / (od + 2);  // the pooled prior, smoothed
                s = ((ni << 16) + 2 * so) / (di + 2);              // this segment, two pseudo-observations of it
            } else if (di > 0) {
                s = ((ni + 1) << 16) / (di + 2);
            } else if (od > 0) {
                s = ((on + 1) << 16) / (od + 2);
            }
            if (s >= 0 && prev[i] >= 0 && s > prev[i]) s = prev[i];
            sv[(size_t)i * ev_max + d] = (int)s;
            prev[i] = (int)s;
        }
    }
    for (int i = 0; i < n; i++) {  // no evidence at a depth anywhere: halve the deepest estimate per row
        int prev = -1;
        for (int d = 1; d <= kmax; d++) {
            int& s = sv[(size_t)i * ev_max + d];
            if (s < 0) s = prev >= 0 ? prev >> 1 : -1;
            prev = s;
        }
    }
}

// [evrows2] the rows of every segment with the stage's loss priced in. Same contract as alloc_rows (kb + 1 rows
// are mandatory; sum(out) <= maxm; never past the match, the ceiling or maxm; ties: larger value of the next row,
// then the larger val weight, then the larger remaining room, then the lower index), but the value of a row is no
// longer linear in the rows held: the next row of segment i is worth S_i(d) - lambda * c_row accepted tokens, where
// S_i is that segment's own survival at draft depth d (ev_surv_tables) and c_row is one row's full stage pass in
// accepted-token units (0.56 ms/row for the added lookup row; the 0.424 average also prices the two MTP rows).
// highest next-row value: the water-fill of a concave value, which stops at the interior maximum where the next row
// no longer pays for the stage time it occupies (sum(out) may then stay below maxm: the unused rows are the win).
// lambda <= 0 (FLASH_PPB_EVDROP=0, the default) or no survival table: alloc_rows exactly - today's plan.
// Pure: no env, no state, no log; unit-tested next to alloc_rows.
inline int alloc_rows_ev(const int* sv, const int* match, const int* val, int kb, int n, int maxm, int* out, int ceiling,
                         double lambda, double c_row) {
    if (n <= 0 || !out) return 0;
    bool any = false;
    for (int i = 0; sv && i < n && !any; i++)
        for (int d = 1; d < ev_max && !any; d++) any = sv[(size_t)i * ev_max + d] >= 0;
    if (!any || !(lambda > 0.0) || !(c_row > 0.0)) return alloc_rows(match, val, kb, n, maxm, out, ceiling);
    const int base = std::max(0, kb) + 1;
    int sum = 0;
    for (int i = 0; i < n; i++) out[i] = base, sum += base;
    if (maxm <= sum) return sum;
    std::vector<int> room((size_t)n, 0);
    std::vector<long long> w((size_t)n, 0);
    for (int i = 0; i < n; i++) {
        const int m = match ? std::max(0, std::min(match[i], maxm)) : 0;
        int hi = 1 + m;
        if (ceiling > 0) hi = std::min(hi, ceiling);
        room[i] = std::max(0, hi - base);
        w[i] = val ? std::max(0, val[i]) : 0;
        if (w[i] == 0) w[i] = m;
    }
    long long cost = (long long)(lambda * c_row * 65536.0 + 0.5);  // one row's pass, Q16 accepted tokens
    if (cost < 0) cost = 0;
    int left = maxm - sum;
    while (left > 0) {
        int best = -1;
        long long bestv = 0;
        for (int i = 0; i < n; i++) {
            if (out[i] - base >= room[i]) continue;
            const int d = out[i];  // rows held = 1 anchor + d drafts: the next row offers draft d
            if (d <= 0 || d >= ev_max) continue;
            const int s = sv[(size_t)i * ev_max + d];
            if (s < 0) continue;
            const long long v = (long long)s - cost;
            bool take;
            if (best < 0) take = true;
            else if (v != bestv) take = v > bestv;
            else if (w[i] != w[best]) take = w[i] > w[best];
            else take = (room[i] - (out[i] - base)) > (room[best] - (out[best] - base));
            if (take) best = i, bestv = v;
        }
        if (best < 0 || bestv <= 0) break;  // the interior maximum: no next row pays for its stage pass
        out[best]++;
        left--;
    }
    sum = 0;
    for (int i = 0; i < n; i++) sum += out[i];
    return sum;
}
```

Почему отдельные функции, а не правка `alloc_rows`: при λ=0 вызывается ровно старый код, поэтому дефолт и unit-тест не могут измениться; `alloc_rows` остаётся чистым и с прежней сигнатурой. Обе функции host-only (как и `alloc_rows`: `std::vector` уже используется), без env/state/лога; сложность `ev_surv_tables` — `O(n·H·64) ≈ 1k` операций на запуск.

### 3.3 `src/flash/flash_pp.cpp` — ветка по флагу в блоке EVROWS (stage 0)

Якоря: `flash_pp.cpp:1186` (`evrows`), `:1216` (`ceil_rows`), `:1219` (`alloc_rows`). Диф (контекст — сегодняшние строки):

```diff
             static const int evceil = env_int("FLASH_PPB_EVCEIL", 0);
+            static const double evdrop = env_double("FLASH_PPB_EVDROP", 0.0);  // [evrows2] lambda; 0 = today
             const int ceil_rows = evceil > 0 ? evceil : lkb::row_ceiling(MAXM, n, bk_);
             g.currows.assign((size_t)n, bk_ + 1);
             g.curlim.assign((size_t)n, bk_);
             lkb::alloc_rows(mt.data(), vl.data(), bk_, n, MAXM, g.currows.data(), ceil_rows);
+            if (evdrop > 0.0) {  // [evrows2] price a row stage pass before cutting it
+                constexpr int EH = 8;  // steps of history per segment
+                std::vector<int> sh((size_t)n * EH, 0), lh((size_t)n * EH, 0), hh((size_t)n, 0);
+                double ahat = 0.0;
+                long long plan = 0;
+                for (int i = 0; i < n; i++) plan += g.currows[i];  // today EVROWS plan: the operating point
+                for (int i = 0; i < n; i++) {
+                    const BgSlot& b = bs_[g.cur[i]];
+                    const int h = std::min<int>((int)b.steps.size(), EH);
+                    const bool hl = (int)b.lims.size() >= h;
+                    for (int j = 0; j < h; j++) {  // the last h steps, oldest first
+                        sh[(size_t)i * EH + j] = b.steps[b.steps.size() - h + j];
+                        lh[(size_t)i * EH + j] = hl ? b.lims[b.lims.size() - h + j] : 0;
+                    }
+                    hh[i] = h;
+                    ahat += b.steps.empty() ? (double)(bk_ + 1) : (double)std::max(bk_ + 1, b.steps.back());
+                }
+                // c_row = 0.56 ms/row * the launch tok/ms rate: one row full stage pass in accepted tokens
+                const double rate = ahat / (10.71 + 0.424 * (double)std::max<long long>(1, plan));
+                std::vector<int> sv((size_t)n * lkb::ev_max, -1);
+                lkb::ev_surv_tables(sh.data(), lh.data(), n, EH, hh.data(), lkb::ev_max - 1, sv.data());
+                lkb::alloc_rows_ev(sv.data(), mt.data(), vl.data(), bk_, n, MAXM, g.currows.data(), ceil_rows, evdrop,
+                                   0.56 * rate);
+            }
```

`plan` берётся по **сегодняшнему** плану EVROWS: это операционная точка, в которой считается теневая цена строки (`T̂`). Второй проход не нужен: `alloc_rows_ev` получает уже посчитанный `c_row` и только перераспределяет строки. `lh` защищён от короткого `b.lims` (на практике длины равны: обе вектора пушатся в `bg_take` рядом).

### 3.4 `tests/lk_budget_unit.cpp` — новые проверки (перед `if (fails) return 1;`)

```cpp
    // [evrows2] per-row survival from the segment's own history: Kaplan-Meier by cohort, pooled across the launch,
    // Beta(1,1) smoothing, and a 1/2-hazard continuation past the deepest offered row.
    {
        // two steps of one segment: 8 of 8 drafts, then 4 of 16
        const int st[2] = {9, 5}, lm[2] = {8, 16}, h[1] = {2};
        std::vector<int> sv((size_t)lkb::ev_max, -1);
        lkb::ev_surv_tables(st, lm, 1, 2, h, lkb::ev_max - 1, sv.data());
        for (int d = 1; d <= 4; d++) EXPECT(sv[d] == ((2 + 1) << 16) / (2 + 2));   // both reached: 3/4
        for (int d = 5; d <= 8; d++) EXPECT(sv[d] == ((1 + 1) << 16) / (2 + 2));   // one reached: 2/4
        for (int d = 9; d <= 16; d++) EXPECT(sv[d] == ((0 + 1) << 16) / (1 + 2));  // offered once, not reached: 1/3
        EXPECT(sv[17] == (sv[16] >> 1));                                           // past the evidence: 1/2 per row
        EXPECT(sv[18] == (sv[17] >> 1));
        EXPECT(sv[1] > sv[5] && sv[5] > sv[9] && sv[9] > sv[17]);                  // monotone, as survival must be
        // a fresh segment with no history of its own inherits the launch's pooled prior
        const int st2[4] = {9, 5, 0, 0}, lm2[4] = {8, 16, 0, 0};
        const int h2[2] = {2, 0};
        std::vector<int> sv2((size_t)2 * lkb::ev_max, -1);
        lkb::ev_surv_tables(st2, lm2, 2, 2, h2, lkb::ev_max - 1, sv2.data());
        for (int d = 1; d <= 16; d++) EXPECT(sv2[lkb::ev_max + d] == sv2[d]);
        // a launch with no history at all stays unknown: alloc_rows_ev must keep today's plan
        const int h0[1] = {0};
        std::vector<int> sv3((size_t)lkb::ev_max, -1);
        lkb::ev_surv_tables(st, lm, 1, 2, h0, lkb::ev_max - 1, sv3.data());
        for (int d = 1; d < lkb::ev_max; d++) EXPECT(sv3[d] == -1);
    }
    // [evrows2] lambda 0 is today's alloc_rows exactly, and every plan keeps the invariants
    {
        const int ms[6] = {0, 8, 16, 32, 64, 5}, vs[6] = {0, 8, 32, 16, 64, 5};
        for (int n = 1; n <= 3; n++)
            for (int kb : {0, 2, 4})
                for (int ceil : {0, 12, 17, 64}) {
                    int a[6], b[6];
                    lkb::alloc_rows(ms, vs, kb, n, 64, a, ceil);
                    lkb::alloc_rows_ev(nullptr, ms, vs, kb, n, 64, b, ceil, 0.3, 0.38);
                    for (int i = 0; i < n; i++) EXPECT(a[i] == b[i]);
                    std::vector<int> none((size_t)n * lkb::ev_max, -1);  // no history anywhere: still today's plan
                    lkb::alloc_rows_ev(none.data(), ms, vs, kb, n, 64, b, ceil, 0.3, 0.38);
                    for (int i = 0; i < n; i++) EXPECT(a[i] == b[i]);
                    std::vector<int> flat((size_t)n * lkb::ev_max, 65536);  // survival 1: the penalty alone
                    const int s = lkb::alloc_rows_ev(flat.data(), ms, vs, kb, n, 64, b, ceil, 0.3, 0.38);
                    int t = 0;
                    for (int i = 0; i < n; i++) {
                        t += b[i];
                        EXPECT(b[i] >= kb + 1);
                        const int hi = std::min(1 + std::max(0, ms[i]), ceil > 0 ? ceil : 64);
                        if (hi > kb + 1) EXPECT(b[i] <= hi);
                        if (ceil > kb + 1) EXPECT(b[i] <= ceil);
                    }
                    EXPECT(t == s && t <= 64);
                }
    }
    // [evrows2] the interior maximum: a segment whose chain dies at draft 6 buys exactly drafts 3..5; rows stay
    // unspent although maxm allows them, and today's plan would have spent the whole 64
    {
        const int ms[2] = {40, 40}, vs[2] = {40, 40};
        std::vector<int> sv((size_t)2 * lkb::ev_max, 0);
        for (int d = 1; d < lkb::ev_max; d++) {
            sv[d] = d <= 5 ? 65536 : 0;                 // segment 0 dies at draft 6
            sv[lkb::ev_max + d] = d <= 8 ? 65536 : 0;   // segment 1 dies at draft 9
        }
        int out[2] = {0, 0};
        const int sum = lkb::alloc_rows_ev(sv.data(), ms, vs, 2, 2, 64, out, 0, 0.3, 0.38);
        EXPECT(out[0] == 6 && out[1] == 9 && sum == 15);  // 3 base rows + the surviving drafts, then stop
        EXPECT(sum < 64);                                 // the interior maximum: rows stay unspent
        int today[2];
        EXPECT(lkb::alloc_rows(ms, vs, 2, 2, 64, today, 0) == 64);
        EXPECT(today[0] > 6 && today[1] > 9);
        // the cost threshold: S = 0.20 is worth a row at lambda 0.3 (0.20 > 0.114) but not at 0.6 (0.20 < 0.228)
        const int m1[1] = {40}, v1[1] = {40};
        int o1[1] = {0};
        std::vector<int> low((size_t)lkb::ev_max, (int)(0.20 * 65536));
        EXPECT(lkb::alloc_rows_ev(low.data(), m1, v1, 2, 1, 64, o1, 0, 0.6, 0.38) == 3);   // base only
        EXPECT(lkb::alloc_rows_ev(low.data(), m1, v1, 2, 1, 64, o1, 0, 0.3, 0.38) == 41);  // 3 + 38 room
        // more lambda (or a dearer stage) never buys more rows
        std::vector<int> g((size_t)2 * lkb::ev_max, 0);
        for (int d = 1; d < lkb::ev_max; d++) {
            const int x = d <= 4 ? 65536 : d <= 8 ? 49152 : d <= 16 ? 32768 : 16384;
            g[d] = g[lkb::ev_max + d] = x;
        }
        int prev = 1 << 30;
        for (double lam : {0.0, 0.1, 0.3, 0.6, 1.0, 1.5}) {
            const int s = lkb::alloc_rows_ev(g.data(), ms, vs, 2, 2, 64, out, 0, lam, 0.38);
            EXPECT(s <= prev);
            prev = s;
        }
        // the same lambda with a dearer row c_row also never buys more
        prev = 1 << 30;
        for (double c : {0.05, 0.20, 0.38, 0.80, 1.60}) {
            const int s = lkb::alloc_rows_ev(g.data(), ms, vs, 2, 2, 64, out, 0, 0.6, c);
            EXPECT(s <= prev);
            prev = s;
        }
    }
```

Что именно закреплено:

| проверка | что ловит |
|---|---|
| точные значения `S(d)` для истории `8/8, 4/16` | ошибку формулы KM, сглаживания, монотонности, хвоста 1/2 |
| свежий сегмент получает pooled prior; launch без истории → −1 | поломку pooling и fallback |
| λ=0 и «нет истории» — массивы равны `alloc_rows` на сетке n=1..3, kb=0/2/4, ceiling=0/12/17/64 | регрессию дефолта и сигнатуры |
| база, `sum<=64`, `<=1+match`, `<=ceiling` при λ>0 | инварианты аллокации |
| интерьер: 6+9=15 строк при maxm=64; сегодняшний план — 64 | сам внутренний максимум (неистраченные строки) |
| порог `S=0.20`: 3 строки при λ=0.6, 41 при λ=0.3 | знак и величину `λ·c_row` |
| монотонность по λ и по `c_row` | детерминизм и отсутствие «больше штраф — больше строк» |

### 3.5 Инварианты

| свойство | как сохранено |
|---|---|
| `sum(out) <= maxm` | старт с `n·base`, каждая строка уменьшает `left = maxm − n·base`; выход по `left == 0` |
| базовые строки | `out[i] = kb+1` до любого распределения; `match < kb` не отнимает базу |
| water-fill | жадность по `EV` следующей строки — это точный water-fill вогнутой ценности; при λ=0 работает старый water-fill без изменений |
| детерминизм | сравнения в Q16 `long long`, без FP-сравнений; нет состояния и лога; env читается один раз; тай-брейки как в `alloc_rows` (ценность → `val` → остаток room → меньший индекс) |
| потолки | `room[i] = min(1+match[i], ceiling) − base`, как в `alloc_rows`; `d = out[i] < ev_max` |
| дефолт | `alloc_rows` не тронут; λ≤0/нет истории — вызов старого кода |

### 3.6 Размер и проверка

Патч: **+239/−0** — `src/lk_budget.h` +120/−0 (блок §3.2: 119 строк кода + пустая), `src/flash/flash_pp.cpp` +25/−0, `tests/lk_budget_unit.cpp` +94/−0. Готовый unified diff — `docs/EVROWS2.patch` (3 файла, по одному хунку: `@@ -348,4 +348,124 @@` в `lk_budget.h`, `@@ -1213,10 +1213,35 @@` в `flash_pp.cpp`, `@@ -607,6 +607,100 @@` в `tests/`). Новых зависимостей нет.

Прогон на копии (не в дереве): `g++ 15.3.0 -O2 -std=c++17`, Ubuntu 24.04, `/tmp/ev2`:

* исходный `tests/lk_budget_unit.cpp` (613 строк) — exit 0;
* патченный тест (613 + 95 строк) — exit 0, все новые `EXPECT` прошли;
* хунк `flash_pp.cpp` — `g++ -std=c++17 -Wall -Wextra -fsyntax-only` со стабами (`BgSlot`/`BgGroup`/`env_*`/`lkb`): OK, без предупреждений;
* демо-пример типичной истории c=4 (4 шага: предложено 14/14/17/32, принято 12/12/8/9):

```
S(d): 1..8:0.944  9:0.722  10..12:0.500  13..32:0.056  33:0.028  34:0.014
EVROWS today: 20 + 20 = 40 rows (ceiling 20)
EVDROP=0.1: 20 + 20 = 40 rows (drafts 17/17)
EVDROP=0.3: 13 + 13 = 26 rows (drafts 10/10)
EVDROP=0.6: 13 + 13 = 26 rows (drafts 10/10)
```

Вывод из демо: на этой истории λ=0.1 **инертен** (порог 0.054 ниже сглаженного пола кохорты 0.056), а 0.3 и 0.6 дают один и тот же план 13+13=26. Это ожидаемо: KM-оценка падает ступенькой на границе кохорт, поэтому армы — брекет, а не тонкая сетка. Отсюда и выбор первого λ=0.6: он единственный из требуемых, кто уверенно отделяет мёртвый хвост от платящего.

## 4. Измерение, которое решает

### 4.1 Сборка и предполётная проверка

```bash
cd /home/aleksei/Projects/homelab/ai/qengine
# CPU-тест до сборки образа (GPU не нужен)
g++ -O2 -std=c++17 -Isrc tests/lk_budget_unit.cpp -o /tmp/lk_budget_unit && /tmp/lk_budget_unit
docker build -t qengine:w64-ev2 .        # тот же Dockerfile, что у последнего измеренного арма
```

До первого docker-run проверить, что новый бинарь содержит флаг (`FLASH_PPB_EVDROP` в `strings`/`--help` не обязан быть) и что `ev1` (λ=0) даёт **тот же** план, что и до патча: в `lkstats` `rows` и `accept_rate` совпадают с прошлой сборкой в пределах шума.

### 4.2 Команда (12 прогонов, рандомизированный полноблочный порядок)

```bash
cd /home/aleksei/Projects/homelab/ai/qengine
bash bench/w64/abrun.sh --image qengine:w64-ev2 --reps 3 --seed 20261214 \
  --scenarios edit,repeat --conc 4 --reqs 2 --max-tokens 400 --warm 1 --temperature 0 \
  --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 \
  --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5 \
  --env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 \
  --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt \
  --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=31 \
  --env FLASH_PPB_EVROWS=1 \
  --arm 'ev1' \
  --arm 'ev2_010|FLASH_PPB_EVDROP=0.1' \
  --arm 'ev2_030|FLASH_PPB_EVDROP=0.3' \
  --arm 'ev2_060|FLASH_PPB_EVDROP=0.6' \
  --baseline ev1 --metric agg_tok_s --stat-scenario edit --stat-conc 4
```

* Каждый прогон — свой контейнер, свой пустой корпус, свой порт (`abrun.sh`), поэтому ring и VRAM-layout не текут между армами.
* Порядок — randomized complete block: каждый арм ровно один раз за раунд, порядок внутри раунда шаффлится от `--seed`; 12 прогонов ≈ 45–60 мин.
* `ev1` — сегодняшний EVROWS **на этой же сборке** (λ=0); исторические 945.3 из `e2r_*` — только контекст, не база сравнения.
* `stats.py` сам печатает n/mean/stdev/95 % CI и Welch + bootstrap-CI разницы каждого арма против `ev1`; конфиги хард-чекаются (base_env общий, treatment — только `FLASH_PPB_EVDROP`).

### 4.3 Паритет

Greedy-текст должен совпасть побитово (температура 0). `abrun.sh` кладёт файлы `results/ab_<run>_<arm>_r<N>.json`; для каждого λ и каждого повтора:

```bash
python3 bench/w64/parity.py bench/w64/results/ab_<run>_ev1_r1.json bench/w64/results/ab_<run>_ev2_060_r1.json
```

Критерий: `parity.py` exit 0 и «4 identical, 0 different of 4» (2 сценария × 2 запроса) на **всех** повторах. Паритет — жёсткий дисквалификатор: арм с расхождением текста не рассматривается, даже если он быстрее.

### 4.4 Решающее правило (pre-registered)

```
r_a = mean(agg_tok_s | edit, c=4, arm a) / mean(ev1)
STOP:      max_a r_a <= 1.05 -> FLASH_PPB_EVDROP остаётся 0, отрицательный результат фиксируется
CANDIDATE: r_a > 1.05 AND bootstrap-CI разницы не содержит 0 AND Welch p < 0.05 AND parity 4/4
CONFIRM:   +3 повтора {ev1, a} (новый run id, тот же seed-рецепт); дефолт меняется только если r_a > 1.05 и CI снова не содержит 0
BORDERLINE: r_a > 1.05, но CI содержит 0 -> это не победа; либо 3 доп. повтора, либо стоп
DISQUALIFY: parity != 4/4, или регрессия на fresh-гарде (один прогон на арм, вне решения)
```

Stop rule сформулирован как скрин: **отсутствие оценки >1.05× останавливает работу**, наличие — только открывает подтверждение. Это важно, потому что MDE при n=3 и σ=5 % равен **15.2 %** (`docs/BENCH.md` §2): эффект +5 % тремя повторами не доказывается. Если точка попала в 1.03…1.08×, честный ярлык — BORDERLINE, и нужны 5–6 повторов на арм (или явное решение лида о риске).

### 4.5 Что смотреть в механизме

Из каждого JSON (`lkstats`, `groups`):

* `rows/steps` — фактическая средняя ширина шага: главный признак, что арм вообще что-то сделал (`ev1` ≈ 20/сегмент на длинном match, λ=0.6 на демо-истории ≈ 13);
* `wide/elig` и `offered/accepted/accept_rate` — не режет ли λ платящие строки (accept_rate не должен падать сильнее, чем доля строк);
* `match`/`match_max` — не изменился ли вход (match не зависит от плана);
* `parity` — текст; `fresh` — гард на не-копирующую нагрузку.

Опционально (вне патча, 3 строки под `FLASH_LK_STATS`): `[evrows2] lambda=… c_row=… rows=… sum=…`, чтобы видеть `c_row` на каждом запуске. Для решения достаточно `rows` из `lkstats`.

### 4.6 Что убьёт результат

* паритет: любой DIFF в тексте;
* арм инертен: `rows` не изменился (λ слишком мал для данной истории) — это не «нет эффекта», это «не проверили»; в демо так ведёт себя λ=0.1;
* выигрыш только в `repeat`, но не в `edit` (копирующая фикстура, `docs/REFS.md` §4: результат про copy-нагрузку, а не про стадии);
* `fresh` регрессирует сильнее, чем `edit` выигрывает. Гард: отдельный прогон `abrun.sh --scenarios fresh --reps 1 --seed 7` с теми же армами (4 прогона, вне решения), сравнить `per_stream_tok_s` и текст;
* принятые токены падают пропорционально строкам — тогда `A/T` не растёт и выигрыша нет (это и есть проверка гипотезы: режем только строки с `S < λ·c_row`).

## 5. Риски и открытые вопросы

1. **Обратная связь.** `S` оценивается по прошлым планам: широкий план → низкий `S` → узкий план → `S` растёт. Окно 8 шагов, Beta(1,1), pooled prior и монотонный clamp демпфируют, но гистерезис возможен. Мерить разброс `rows` по прогонам; если осциллирует — EWMA по `S` или пол на `room` (не менять в этом патче).
2. **Фиксированная точка `c_row`.** `c_row` считается по сегодняшнему плану (40 строк), а после среза T падает, и `c_row` должен вырасти; итерация «план → цена → план» сходится, но за один запуск мы делаем один шаг. Поэтому λ=0.6 < 1.0 оставляет 40 % запаса до точного условия; если 0.6 выиграет, следующий арм — λ=1.0.
3. **Смещение и малые выборки.** KM по 1–8 шагам шумный; `S` глубже максимальной предложенной строки — экстраполяция 1/2. При успехе калибровать хвост отдельным флагом (`FLASH_PPB_EVTAIL`), не в этом патче.
4. **`row_ceiling` per-segment vs per-launch.** `row_ceiling(MAXM,n,kb)=n·(kb+1)+14` по комментарию — это строки **запуска**, а передаётся как per-segment ceiling; при n=2 план доходит до 40 строк, а не 20. EVROWS2 это не чинит (цена и план считаются по факту), но в измерении обязательно писать `Σcurrows`; если окажется, что задумано 20/запуск — это отдельный фикс, и его эффект нельзя приписывать EVROWS2.
5. **Копирующая фикстура.** `edit/repeat` — это режим lookup; на `fresh` строки почти не покупаются (`room` мал), поэтому ожидаемый эффект там ~0, но проверять гардом надо.
6. **Армы грубые.** 0.1 ниже пола сглаживания (инертен), 0.3 у пола, 0.6 информативен; если 0.3 и 0.6 дают одинаковый `rows`, это один арм, а не два — фиксировать в отчёте.
7. **Эффект может быть меньше shard-овских 54 %.** У нас нет каскадной отмены: отвергнутая строка оплачена один раз, а не убивает очередь. Потолок выигрыша — доля мусора × (1 − S_порог), на демо-истории это ~14 из 40 строк (35 %) при потере ~0.8 принятых токена — ожидаемо +0…10 %, как в P4.

## 6. Приложение: ссылки и как воспроизвести

* shard: [README](https://github.com/leyten/shard), [V4_PIPELINE_EFFICIENCY](https://github.com/leyten/shard/blob/master/docs/V4_PIPELINE_EFFICIENCY.md), [V4_FLASH_ENGINE](https://github.com/leyten/shard/blob/master/docs/V4_FLASH_ENGINE.md), [метаданные GitHub API](https://api.github.com/repos/leyten/shard) (Apache-2.0, `pushed_at` 2026-10-28).
* наши измерения: `docs/REFS.md` §4 (+22.6 %, CI, t), `docs/BENCH.md` §2 (MDE) и §4 (10.71+0.424, 0.56/1.27, колено 17/33, порог 0.41);
* код: `src/lk_budget.h:166` (`row_ceiling`), `:303` (`alloc_rows`); `src/flash/flash_pp.cpp:1186` (`evrows`), `:1216`/`:1219` (`ceil_rows`/`alloc_rows`); `src/flash/flash_capi.cpp:8024` (`FLASH_PPB_AHEAD=4`); `src/flash/flash.h:172` (`MAXM=64`); `src/env.h:66` (`env_double`);
* прогон патча на копии: `/tmp/ev2` на homelab (`lk_budget.h`, `lk_budget_unit.cpp`, `ev2_demo.cpp`; исходники — копия дерева, `src/` не менялся);
* проверки: `g++ -O2 -std=c++17 -I. lk_budget_unit.cpp -o lk_budget_unit && ./lk_budget_unit` → exit 0; `./ev2_demo` — вывод §3.6.

Итог: патч готов к применению как предложение, дефолт не меняет поведение; решает один A/B из 12 прогонов с заранее зафиксированным stop rule.

---

*Документ подготовлен без запуска GPU/docker и без правок `src/`: только чтение кода, измеренных JSON и публичного репозитория shard; патч проверен компиляцией копии.*
