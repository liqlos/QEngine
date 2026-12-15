# DFlash2 на последней стадии PP при C > 1: план

Worktree: `/home/aleksei/Projects/homelab/ai/qengine` (`feat/w64-pp`). Документ — план, не код. Все ссылки `файл:строка` — на
состояние дерева на 13.12.2026, 23:00. Базовая линия, к которой всё примеряется: `FLASH_DFLASH_PP=2`
на сплите 20/20 (WIDE64.md:393-405) и TP2-эталон (WIDE64.md:213-221).

Ограничение задачи: C > 1 — то есть в одном батчевом шаге несколько сегментов, у каждого свой слот,
свой KV-регион и своё кольцо драфтера. PP-стадия декодирует батчевыми шагами (`batch_launch`:
flash_pp.cpp:628, 918, 1201), а не-драфтерная ветка одиночного пути на PP прямо запрещена
(`CHECK(!p_.pp())`, flash.cu:12624); драфтер там живёт только в батчевом шаге (`dfl_batch`,
flash_batch.cuh:812). Значит вся работа — про батчевый шаг. (Оговорка про dfl-ветку `spec_launch` —
в разделе 8.)

## 0. Кратко

1. Гейт `nseg == 1` (flash_batch.cuh:806) стоит не из-за арифметики строк, а из-за одного кольца на
   воркер (flash_dfl.cuh:713-761). Кольцо K/V + теги = 10.32 MiB на слот — это и есть цена C > 1.
2. Кольцо надо сделать per-slot (`DflSlot*` в device, ядро берёт `const Ring*` вместо `Ring` по значению),
   а `dfl_bind`/`store` на каждом шаге убрать совсем: при C=4 сегодняшний `dfl_bind` копировал бы
   21.6 МБ на смену слота, то есть на каждом шаге.
3. Tap-ринг (`tring`, индекс `pos % TR`) при C > 1 ломается дважды: коллизии позиций между слотами и
   склейка `*pos + r` в `k_tap_pos`/`k_tap_gather`/`k_kv_ctx`. Строки надо адресовать по номеру строки
   шага, а не по позиции; позиция нужна только на запись в кольцо, и она уже есть в плане на сегмент.
4. В графе всё это можно держать без единого D2H: метаданные шага уже едут в граф через pinned
   `bseg_h_` (flash_batch.cuh:767), а принимаемые строки и якорь лежат на device (`bacc_`, `svp_`).
   Урок PP=2 (шаг вне графа + D2H, flash_batch.cuh:976-993) нужен только чтобы доказать корректность.
5. Стадия 1: два слота, одинаковый k, без lookup. Критерий приёмки: побайтовый паритет 8/8 и доля
   принятых на каждом слоте >= 0.9 от его же C=1.

## 1. Что мешает сейчас

### 1.1 Гейт

```c
// src/flash/flash_batch.cuh:801-812
// [w64-dflpp] one conversation on the last stage: the DFlash2 block replaces the MTP chain. The draft count stays
// the plan's k (the next step's row plan is the driver's: a longer chain needs a channel for the count). C > 1
// would need a ring per slot, so MTP then.
static const bool dfl_pp_on = env_int("FLASH_DFLASH_PP", 0) != 0;
static const bool dfl_in_graph = env_int("FLASH_DFLASH_PP", 0) == 1;  // 2: the step runs after the graph
const bool dfl_step = dfl_pp_on && dfl_in_graph && dfl_ && nseg == 1 && k > 0 && m > 1;
if (dfl_step) dfl_batch(m - 1, std::min(m - 1, 7), nseg, bseg_d_, bslots_[0]);
```

Комментарий в коде сам называет причину: `C > 1 would need a ring per slot`. Всё остальное —
следствия: `dfl_batch` жёстко берёт `nseg != 1 -> return` (flash_dfl.cuh:1364), один сегмент
(`bslots_[0]`, `svp_ + 2 * slot`), один якорь (`k_set_tok` читает `anchor[*acc]`, flash_dfl.cuh:504).

### 1.2 Одно кольцо, один ctx_pos, один store

`Dfl` (flash_dfl.cuh:713-761) держит по одному экземпляру всего пошагового состояния:

| поле | строка | что это |
|---|---|---|
| `dfq::Ring ring` | 734 | `k[NL]`, `v[NL]`, `tag` — кольцо K/V на 2112 позиций |
| `int ctx_pos` | 754 | host: «позиции ниже этой в кольце» |
| `std::map<int,Store> store` | 749 | pinned-host копия кольца на слот (10.82 МБ) |
| `bool dirty` | 750 | кольцо менялось с момента сохранения в store |
| `int tr_slot, tr_lo, tr_hi` | 753 | чей непрерывный прогон лежит в tap-ринге |
| `bf16* tring` | 736 | tap-ринг `[TR=512][NT][DH]`, индекс `pos % TR` |
| `bf16* tap` | 735 | staging `[tapcap=2048][NT][DH]` для контекст-пасса |
| `int* lpos` | 737 | device-слово позиции для catch-up |

`dfl_slot_` (flash.h:2242) — «чей промпт лежит в кольце». Переключение — `dfl_bind`
(flash_dfl.cuh:1668-1715): старое кольцо уходит в pinned `store` (1674-1694), новое
приезжает оттуда (1697-1705), затем `dfl_reset(ctx)` (1708/1712). Один переключатель =
2 x 10.82 МБ копий на `st_`. При C=4 слоты чередуются каждый шаг: 21.6 МБ PCIe на шаг,
плюс синхронность с шагом. Это не «оптимизация», это блокер: per-slot кольца в VRAM убирают
и копии, и `store` (в pinned остаются только кодбуки, 254 МБ, flash_dfl.cuh:1758-1762).

### 1.3 Tap-ринг индексируется позицией

```c
// src/flash/flash_dfl.cuh:64-78
// decode verify rows: x rows [0, m) at positions *pos + r -> tap ring rows (*pos + r) % TR
constexpr int TR = 512;
__global__ void k_tap_pos(const bf16* x, const int* pos, int j, bf16* ring) {
    const int r = blockIdx.x, d = (*pos + r) % TR;      // <-- одна позиция на весь блок строк
    ...
}
__global__ void k_tap_gather(const bf16* ring, const int* pos, bf16* out) {
    const int r = blockIdx.x, d = (*pos + r) % TR;      // <-- то же самое при чтении
    ...
}
```

В батчевом стволе `dfl_tap` зовётся с `curpos_ = rpos_` (flash_batch.cuh:688, 698;
ветка flash_dfl.cuh:1103-1106), то есть ядро читает `rpos_[0] + r`. Для одного сегмента это
верно (`rpos_[r] = base + r`, k_bmeta:25). Для двух — уже нет: на границе сегмента `rpos_`
прыгает, и строки второго слота пишутся/читаются по чужим позициям. То же в контекст-пассе:
`k_kv_ctx` считает `p = *pos + row0 + t` (flash_dfl.cuh:177), и `dfl_batch` скармливает сразу все
`m` строк одним куском (flash_dfl.cuh:1368-1369).

### 1.4 Хост-протокол внутри графа

`batch_launch` захватывает `batch_body` в CUDA-граф (flash_batch.cuh:942-969), а host-часть
драфтера (`dfl_tr_step` / `dfl_bind` / `dfl_catchup`) исполнялась только при захвате — это и был
корень «второй запрос умирает» (WIDE64.md:232-247, 388-391). `FLASH_DFLASH_PP=2` выносит шаг
из графа и получает 94.4 / 77.3 % против 0.3 % у PP=1 (WIDE64.md:396-401), но платит D2H на каждом
шаге (flash_batch.cuh:984-988) и eager-запуск блока.

### 1.5 Что уже доказано

* драфтер грузится на последней стадии PP при `taps_local` (`p_.l0 <= TAPL[0]`, flash_dfl.cuh:800-801):
  сплит 20/20 кладёт слой 20 ровно на границу;
* батчевый шаг умеет отдавать черновики драфтера в `svt_` (`k_dfl_next_b`, flash_dfl.cuh:1343-1350);
* `dfl_block` захватывается в граф (это делал PP=1) — то есть все его ядра capture-safe;
* метаданные шага уже едут в граф из pinned-памяти (`bseg_h_`, flash_batch.cuh:767;
  `kvrb_h_`, 769) и переигрываются с новыми значениями каждый шаг — это ровно тот механизм,
  который предлагает Strata (REF-STRATA-PP.md:400-463, 717-731).

## 2. Пошаговое состояние по слотам

### 2.1 Что именно становится per-slot

| поле | размер на слот | комментарий |
|---|---|---|
| `ring.k[l]`, `l = 0..NL-1` | `RING*DNKV*DHD*2` = 2112*2*128*2 = **1 081 344 Б** x5 = 5 406 720 | по одному указателю на слой |
| `ring.v[l]`, `l = 0..NL-1` | то же x5 = 5 406 720 | |
| `ring.tag[RING]` | 2112*4 = **8 448 Б** | уже пишется позицией (k_kv_ctx:185) |
| **итого кольцо** | **10 821 888 Б = 10.32 MiB** | ровно столько же, сколько сегодня в `store` (dfl_host_bytes:1758-1762) |
| `ctx_pos` | 4 Б | host-зеркало + device-копия |
| `tr_lo`, `tr_hi` | 8 Б | прогон этого слота в его tap-ринге |
| `cold` / `valid` | 4 Б | слот без пригодной истории |
| `tring` (опция, только для catch-up) | `TRS*NT*DH*2`; TRS=256 -> **5 242 880 Б = 5.00 MiB** | см. 3.4 |

Общими остаются: `tap` (staging 2048*5*2048*2 = 41.9 МБ, один на воркер — контекст-пасс идёт по
сегментам последовательно), весь workspace `y/th/kvp/x/dyn/proj/ov/gu/work/logits/tk/pairs/...`
(flash_dfl.cuh:755-758) и `Adapt ad` (правило длины одно на всех).

Арифметика VRAM по N слотов (сверх сегодняшних 0.23 ГБ на карту, WIDE64.md:179-184):

| N | кольца | + per-slot tap-ринг TRS=256 | суммарно к драфтеру |
|---|---|---|---|
| 2 | 20.64 MiB | +10.0 MiB | 0.25 ГБ |
| 4 | 41.3 MiB | +20.0 MiB | 0.27 ГБ |
| 8 | 82.6 MiB | +40.0 MiB | 0.32 ГБ |
| 16 | 165.2 MiB | +80.0 MiB | 0.41 ГБ |
| 32 (потолок kMaxSlots, flash.h:180) | 330.4 MiB | +160 MiB | 0.56 ГБ |

Вывод: N = 8 по умолчанию, N = 16 при `FLASH_DFLASH_SLOTS=16`; 32 — только если карта позволяет.
Кольца сверх бюджета выделять `dalloc_try` и по неудаче понижать N (никогда не бросать `DflNoMem`
из-за колец: `dfl_agree` тогда снимет драфтер со всех карт, flash_dfl.cuh:1819-1825).

### 2.2 Тип и раскладка

Вариант (B) — таблица указателей; рекомендую его: кольцо остаётся ровно `RING` строк, `k_attn`
не трогает свою разбивку на `SPLITS`, ядро получает `const Ring*` и номер слота. Вариант (A)
(арена `slot*RING + p % RING`) дешевле по числу выделений, но требует пересчёта границ в
`k_attn` (flash_dfl.cuh:204-214) и `k_attn_mma` — больше правок в самых горячих ядрах.

```c
// src/flash/flash_dfl.cuh, рядом с Ring (19-23) и Dfl (713)
struct DflSlot {
    dfq::Ring ring;      // k[NL], v[NL] = 10 813 440 B; tag[RING] = 8 448 B
    bf16* tring;         // [TRS][NT][DH] этого слота (catch-up), 0: catch-up выключен
    int ctx_pos;         // позиции ниже этой в кольце (только принятые строки)
    int tr_lo, tr_hi;    // непрерывный прогон этого слота в tring
    int cold;            // 1: истории нет, черновики не даём
};

// в Dfl:
DflSlot* sl = nullptr;   // [nslots] device-массив, адрес фиксирован на всю жизнь (capture-safe)
DflSlot* slh = nullptr;  // host-зеркало (pinned не нужно: меняется только на переходах)
int nslots = 0;

// выделение (dfl_load, после ring.k/v/tag на 1004-1007):
const size_t kvb = (size_t)RING * DNKV * DHD * 2;                 // 1 081 344 B на слой на K
const std::vector<DflSlot> h = dfl_make_slots(n);                 // сначала host, потом одним копированием
for (int s = 0; s < n; s++) {
    for (int l = 0; l < NL; l++) { h[s].ring.k[l] = bb(kvb / 2); h[s].ring.v[l] = bb(kvb / 2); }
    h[s].ring.tag = (int*)dfl_alloc(RING * 4);
    h[s].tring = trs ? bb((size_t)trs * NT * DH) : nullptr;
    CUDA_CHECK(cudaMemset(h[s].ring.tag, 0xff, RING * 4));        // как сейчас для одного кольца (1007)
}
d->sl = (DflSlot*)dfl_alloc(sizeof(DflSlot) * n);
CUDA_CHECK(cudaMemcpy(d->sl, h.data(), sizeof(DflSlot) * n, cudaMemcpyHostToDevice));
```

Ядра получают `const DflSlot* sl, int slot` и берут `sl[slot].ring` вместо `Ring ring` по значению:
один load из global на запуск, в горячем цикле ничего не меняется.

### 2.3 dfl_bind -> вход/выход слота (не на каждом шаге)

```c
// было: dfl_bind(slot, keep) — 2 x 10.82 МБ копий на смену слота (flash_dfl.cuh:1668-1715)
// стало (host, вне шага; зовётся при входе слота в группу и при возврате с MTP):
void Worker::dfl_slot_enter(int slot, int keep) {
    if (!dfl_ || slot < 0 || slot >= dfl_->nslots) return;
    dfq::k_ring_inval1<<<(RING + 255) / 256, 256, 0, st_>>>(dfl_->sl, slot, std::max(0, keep));
    DflSlot& h = dfl_->slh[slot];
    h.ctx_pos = std::max(0, keep);
    h.tr_lo = h.tr_hi = std::max(0, keep);
    h.cold = keep == 0;                       // промпт целиком: истории нет, прогреется пассом
    dfl_->dirty_slots |= 1u << std::min(31, slot);   // (для отладки/учёта)
}

__global__ void k_ring_inval1(DflSlot* sl, int slot, int from) {   // flash_dfl.cuh:511 -> на слот
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < RING && sl[slot].ring.tag[r] >= from) sl[slot].ring.tag[r] = -1;
}
```

На каждом шаге `dfl_bind` не нужен вообще:

* кольцо слота адресуется его номером (2.2), копий нет;
* строки выше якоря в кольцо не попадают — контекст-пасс пишет только принятые строки
  (`k_kv_ctx` с маской `t >= pl.acc`, см. 5.4);
* «протухшая история» ловится не тегом на каждом шаге, а флагом `cold` (2.4) и одной
  инвалидацией на входе.

Инвариант, который надо удержать: **в кольце слота нет ни одной строки с тегом > текущего якоря**.
  Тогда `vis = p >= 0 && p < apos && apos - p < WIN` (flash_dfl.cuh:208, 337) сам отсекает всё
  старое (строка возрастом RING = 2112 > WIN = 2048 гарантированно невидима), и resync не нужен.

### 2.4 Кого пропускать

Правила (все проверяются на host до запуска шага, поэтому попадают в ключ графа):

| условие | источник | что делаем |
|---|---|---|
| `!p_.last()` | flash_dfl.cuh:801 | драфтера нет, MTP |
| `k == 0` | flash_batch.cuh:792 | шаг без черновиков, блока нет |
| `nseg == 0` / `m <= 1` | batch_launch:857-868 | нечего драфтить |
| `rows_s < 2` | bsrow_h_ | у сегмента нет строки-черновика |
| `lim_s == 0` | `lkb::seg_rows`, lk_budget.h:135-140 | принимать нечего (ответ в одном токене от конца) |
| `slot >= dfl_->nslots` | 2.2 | кольца нет: этот сегмент — MTP |
| `cold(slot)` | 2.3 | истории меньше `FLASH_DFLASH_COLDMIN` (по умолчанию 256 строк) |
| `dfl_pick(slot) == 0` | flash_dfl.cuh:1425-1432 (сегодня без аргумента, берёт `cur_slot_` — расширить) | пикер слота выбрал MTP (стадия 2) |
| `rows_s > k + 1` | строки шага = 1 + длинные lookup-черновики | у сегмента уже есть матч длиннее блока (стадия 3) |

«Остаток места» в двух смыслах, и оба уже посчитаны драйвером:

* `b.rem` (сколько токенов ещё нужно ответу) -> `lim` (lk_budget.h:137-139) -> `kd = min(rows-1, min(lim, 7))`;
* `b.room` (место KV-региона в токенах) -> `b.stop` и состав группы (flash_pp.cpp:1014-1023, 1152):
  слот просто не попадает в `slots[]`, и драфтер про него ничего не знает. Это правильно: гейт
  драфтера не должен дублировать планировщик группы.

## 3. Tap-ринг и позиции

### 3.1 Как это работает сейчас

`dfl_tap` (flash_dfl.cuh:1088-1112) — хук в стволе на пяти слоях `TAPL = {20,24,28,32,36}`
(flash_dfl.cuh:17). В декоде он пишет строки в `tring` по позиции (`k_tap_pos`, 66-71), а `dfl_batch`
тут же собирает их обратно в `tap` (`k_tap_gather`, 73-78) и гонит контекст-пасс. Кольцо нужно не
для этого шага, а для `dfl_catchup` (1625-1646): догнать строки, которые прошли через MTP-шаги и не
попали в кольцо драфтера. Отсюда `tr_slot/tr_lo/tr_hi` (1650-1654) — «чей это непрерывный прогон».

### 3.2 Почему C > 1 это ломает

1. **Границы сегментов.** `k_tap_pos`/`k_tap_gather` берут `*pos + r`, где `r = blockIdx.x` — номер
   строки шага. При двух сегментах `rpos_[r]` не равен `rpos_[0] + r` (k_bmeta:25 считает
   `svp[slot*2] + j`). Строки второго слота уедут в чужие позиции и вернутся из чужих.
2. **Коллизии.** `pos % TR` не различает слоты. При c=4 все четыре запроса идут почти вровень
   (одинаковая длина ответа) — они пишут в одни и те же 512 строк, и `tr_lo/tr_hi` теряют смысл.
3. **Один `tr_slot`.** Даже с метками на строку «доверять» можно только одному слоту — сегодня это
   и записано в 751-753.

### 3.3 Решение: строки шага адресуются номером строки, а не позицией

Контекст-пасс не нуждается в tap-ринге вовсе: строки шага уже лежат в `tap` (staging), а позиция
на сегмент известна. Ровно так сделан prefill-путь (`dfl_multi_end` -> `dfl_ctx_src(q, cpos,
`tap + t*NT*DH)`, flash_dfl.cuh:1924). Переносим это на декод:

* хук пишет строки по индексу строки шага, со страйдом `MAXP` на номер сегмента (страйд, а не
  фактическое число строк — тогда адрес источника фиксирован на захвате графа);
* номер сегмента и номер строки внутри него уже есть в `k_bmeta`: `rj_` (номер черновика) и новый
  `rseg_` (номер сегмента), flash_batch.cuh:24-30, 773;
* tap-ринг остаётся только под catch-up и становится per-slot (3.4).

```c
// src/flash/flash_dfl.cuh:66 — новая запись хука для батчевого декода
// row t of the step -> tap staging row (rseg[t] * MAXP + rj[t]); no position, no collisions
__global__ void k_tap_row_b(const bf16* x, const int* rseg, const int* rj, int j, bf16* tap) {
    const int t = blockIdx.x, d = rseg[t] * MAXP + rj[t];
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)t * DH);
    uint4* o = reinterpret_cast<uint4*>(tap + ((size_t)d * NT + j) * DH);
    for (int i = threadIdx.x; i < DH / 8; i += blockDim.x) o[i] = s[i];
}

// dfl_tap, ветка декода (flash_dfl.cuh:1103-1106) после правки:
if (!pf_) {
    if (nseg == 1) dfq::k_tap_pos<<<mc, 256, 0, st_>>>(x_, curpos_, j, dfl_->slh[slot].tring);  // старый путь (host-зеркало указателя)
    else          dfq::k_tap_row_b<<<mc, 256, 0, st_>>>(x_, rseg_, rjb_, j, dfl_->tap);          // новый
    return;
}
```

Позиция нужна только на запись в кольцо драфтера — и там она уже приходит из плана сегмента
(`base + t`), а не из `pos % TR`.

### 3.4 Tap-ринг на слот — только для catch-up

Нужен ровно в одном случае: слот прошёл шаг (его KV продвинулся), а кольцо драфтера — нет
(пикер выбрал MTP, слот пропущен бюджетом, слот вернулся из парковки). Тогда строки надо догнать.
Для этого — `DflSlot.tring` на `TRS` строк (по умолчанию 256 = 5.0 МБ) и своя пара `tr_lo/tr_hi`.
Если разрыв больше `TRS - MAXP`, догонять нечем: слот получает `cold = 1` и не драфтит, пока не
наберёт `FLASH_DFLASH_COLDMIN` строк. Дырки в кольце драфтера не ломают корректность (драфтер —
эвристика, приём решает цель), но роняют приём, поэтому «драфтить с дыркой в 512 строк» хуже,
чем «не драфтить».

```c
// вместо dfl_catchup (flash_dfl.cuh:1625-1646), на слот, host, вне графа (редкий путь)
void Worker::dfl_catchup_slot(int slot, int base) {   // base = первая позиция шага
    DflSlot& h = dfl_->slh[slot];
    int from = std::max({h.ctx_pos, h.tr_lo, base - TRS + MAXP});
    if (from > h.ctx_pos && h.ctx_pos < base)
        dfq::k_ring_inval1<<<(RING + 255) / 256, 256, 0, st_>>>(dfl_->sl, slot, h.ctx_pos);
    for (int r = from; r < base; r += CTXR) {
        const int mb = std::min(CTXR, base - r);
        CUDA_CHECK(cudaMemcpyAsync(dfl_->lpos, &r, 4, cudaMemcpyHostToDevice, st_));
        dfq::k_tap_gather1<<<mb, 256, 0, st_>>>(dfl_->slh[slot].tring, dfl_->lpos, dfl_->tap);  // pos % TRS, host-указатель
        dfl_ctx_slot(slot, mb, dfl_->lpos, 0);
        CUDA_CHECK(cudaStreamSynchronize(st_));      // host-слово позиции переиспользуется
    }
    h.ctx_pos = base;
}
```

## 4. Бюджет строк

### 4.1 Числа

* `MAXM = 64` — строк на запуск, `CHECK(..., m <= MAXM)` (flash.h:172, flash_batch.cuh:868);
* `MAXP = 64` — строк на forward, потолок строк одного сегмента (flash.h:248, lk_budget.h:135-140);
* строк сегмента `r_s = clamp(want_rows_s, k + 1, min(MAXP, rem_s))`, `lim_s = min(r_s - 1, rem_s - 1)`
  (lk_budget.h:135-140); сумма `r_s <= MAXM`, длинные сегменты подрезаются первыми
  (flash_pp.cpp:1163-1172);
* драфтер даёт `kd_s = min(r_s - 1, min(lim_s, dfl_b_ - 1))`, `dfl_b_ <= BLK = 8` (flash_dfl.cuh:14, 1053);
* блок драфтера всегда считает `BLK = 8` строк (k_emb_block:506, k_set_tok:502) — `kd_s` сокращает
  только цепочку, записываемую в `svt_`, а не работу блока.

### 4.2 Арифметика

Для одинакового k по всем сегментам (стадии 1-2):

| nseg | k=2 (3 строки) | k=7 (8 строк) | k=15 | k=31 |
|---|---|---|---|---|
| 1 | 3 | 8 | 16 | 32 |
| 2 | 6 | 16 | 32 | 64 |
| 4 | 12 | 32 | 64 | 128 (нет) |
| 8 | 24 | **64 (ровно)** | 128 (нет) | нет |
| 16 | 48 | 128 (нет) | нет | нет |

То есть при дефолтном блоке 8 (`FLASH_DFLASH_B=8` -> 7 черновиков) бюджет 64 строк вмещает ровно
8 слотов; при MTP k=2 (3 строки) — 21 слот, но слотов всего 32 (`kMaxSlots`, flash.h:180), а на
PP-стадии `alloc_slots` и так режет до `MAXM / 2 = 32` (flash_seq.cu:180-183).

С lookup (стадия 3) `r_s` бывает до 64 у одного сегмента (lk_budget.h:82-90, `draft_rows`), и тогда
`nseg = 2` уже упирается в бюджет: 32 + 32. Это и есть ответ на «что гейт обязан отвергнуть»:
сумма строк, а не число сегментов.

Ключ графа шага (flash_batch.cuh:934-935) уже содержит `nseg`, `k` и `m` для рваного случая:

```c
const long long key = ((long long)lpb_ << 43) | ((long long)bmask_ << 42) | ((long long)con_ << 40) |
                      ((long long)(ragged ? m : 0) << 24) | ((long long)nseg << 16) |
                      ((long long)k << 1) | (bsamp_ ? 1 : 0);
```

Для стадии 3 в ключ надо добавить **вектор строк** (или его хеш): сегодня два рваных шага с
одинаковым `m`, но разной раскладкой (8+24 и 16+16) попадут в один граф, а у драфтера от раскладки
зависит число и сетка запусков. Практика уже есть: `lkb::draft_rows(..., q)` квантует черновики
именно чтобы «fewer batch graph shapes» (lk_budget.h:80-90).

```c
// гейт (замена flash_batch.cuh:804-812); всё считается на host до запуска
const int rows_i = bsrow_h_[i + 1] - bsrow_h_[i];
const int kd_i = std::min(rows_i - 1, std::min(lims ? lims[i] : rows_i - 1, dfq::BLK - 1));
const bool ok_i = dfl_ && p_.last() && k > 0 && m > 1 && rows_i >= 2 && kd_i > 0 &&
                  slots[i] < dfl_->nslots && !dfl_slot_cold(slots[i]) && dfl_pick(slots[i]) == 1;
bseg_h_[kBsegDfl + i] = ok_i ? ndfl : -1;      // dflrank: индекс блока в плане или -1
if (ok_i) bseg_h_[kBsegDflS + ndfl++] = i;     // компактный список: блок -> сегмент
bseg_h_[kBsegDflN] = ndfl;                    // число блоков -> в ключ графа
CHECK(m <= MAXM && ndfl <= nseg, "flash batch: dfl plan %d/%d rows %d", ndfl, nseg, m);
```

`ndfl` обязан быть в ключе: число запусков `dfl_block` внутри `batch_body` — это host-цикл, он
фиксируется при захвате. Тогда `(ndfl << 44)` в ключе (или `ndfl` вместо `ragged` для не-рваных
шагов) — и форма графа всегда соответствует числу блоков внутри.

## 5. Вне графа и без синхронизации

### 5.1 Урок `FLASH_DFLASH_PP=2`

```c
// src/flash/flash_batch.cuh:973-993
// [w64-dflpp] FLASH_DFLASH_PP=2: the drafter step runs OUTSIDE the captured graph, so its host-side
// per-step protocol (slot bind, catch-up, the position marker) advances exactly as the single-sequence
// path does; inside the graph the captured launch replays frozen host state
const int dfl_ppv = env_int("FLASH_DFLASH_PP", 0);
if (dfl_ && p_.last() && nseg == 1 && k > 0 && m > 1 && dfl_ppv >= 2) {
    cur_slot_ = slots[0];
    if (dfl_ppv >= 3) spos_ = bases[0];
    else {
        int pv[2] = {0, 0};
        CUDA_CHECK(cudaMemcpyAsync(pv, rpos_, 4, cudaMemcpyDeviceToHost, st_));          // D2H #1
        CUDA_CHECK(cudaMemcpyAsync(pv + 1, svp_ + (size_t)2 * slots[0], 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));                                          // синк #2
        spos_ = pv[1];
    }
    dfl_tr_step(m); dfl_bind(cur_slot_, spos_); dfl_catchup();
    dfl_batch(m - 1, std::min(m - 1, 7), nseg, bseg_d_, slots[0]);
}
```

PP=1 (в графе) даёт 0.3 % на fresh, PP=2 (вне графа) — 77.3 % (WIDE64.md:396-401): замороженное
host-состояние было корнем. PP=3 (без D2H) даёт 31.2 % — потому что `dfl_bind` по `bases[0]` стирает
теги принятых строк (WIDE64.md:404-405). Оба вывода важны: (а) host-протокол нельзя оставлять в
графе, (б) «протокол» существует только потому, что кольцо одно. Per-slot кольца его убирают — и
тогда D2H не нужен вовсе.

### 5.2 Что нужно шагу и откуда это взять

| что | где лежит | нужен D2H? |
|---|---|---|
| позиция якоря каждого слота | `svp_[slot*2]`, device (k_accept_b:343) | нет |
| anchor-токен | `otok_[bacc[s]]`, device (k_next_b:363) | нет |
| принятые строки `acc` | `bacc[s]`, device (k_accept_b:345) | нет |
| `rows` сегмента | `srow[s]`, device (k_bmeta:25) | нет |
| `lim_s` | `bseg_d_ + MAXM`, device (k_accept_b:325) | нет |
| сколько черновиков `kd_s` | host: `rows`, `lim`, `dfl_b_`, `BLK` | нет |
| кого драфтить (`ndfl`) | host: те же + `cold`/пикер | нет |
| host-зеркало позиции | `svpos_[slot]`, flash.h:1499 | нет (обновляется в batch_finish:1183) |
| принятые токены (для ответа) | `bem_h_`, mapped (flash_seq.cu:334-336), читается в batch_finish:1179 | уже есть, синк на 1147 |

То есть **ни одного нового D2H**: всё, что нужно ядрам, уже на device, а всё, что нужно host-решению
(сколько и кого), host знает из своих же `rows`/`lims`/`slots`. Единственный D2H сегодняшнего PP=2
(flash_batch.cuh:985-988) существует только ради `dfl_bind`.

### 5.3 Метаданные шага и первое копирующее ядро

Механизм уже работает в этом файле: `batch_body` кладёт pinned `bseg_h_` в device первой же копией
(flash_batch.cuh:767), `kvrb_h_` — второй (769), и всё это переигрывается каждый шаг графа с новыми
значениями (иначе батчевые шаги не работали бы вообще: slots/lims/rows меняются от шага к шагу).
Драфтеру нужен ровно такой же блок: `ndfl` + по сегменту `{dflrank, kd}`. Его пишет host, читает
первое ядро графа.

```c
// раскладка метаданных шага (flash_seq.cu:321-327, рядом с kBsegId / kBsegMr / kBsegFo)
enum { kBsegDflS = kBsegDfl + MAXM + 1,      // kBsegDfl:  int dflrank[seg] (индекс блока или -1)
       kBsegDflN = kBsegDflS + MAXM + 1 };   // kBsegDflS: int seg[i] (блок -> сегмент), kBsegDflN: int ndfl

// первое ядро графа: план на сегмент (адреса фиксированы, значения свежие каждый replay)
struct DflSeg { int seg, slot, base, acc, nr, kd, apos, anchrow; };   // 32 B
// в Dfl: DflSeg* fl = (DflSeg*)dfl_alloc(sizeof(DflSeg) * MAXM);   // [MAXM], адрес на всю жизнь
//        int ndfl = 0;                                              // host: число блоков шага
__global__ void k_dfl_plan(DflSeg* pl, const int* bseg, const int* srow, const int* bacc,
                           const int* svp, int ndfl) {
    const int i = threadIdx.x;
    if (i >= ndfl) return;
    const int seg = bseg[kBsegDflS + i];                  // блок -> сегмент (список собран на host)
    const int slot = bseg[seg], r0 = srow[seg], nr = srow[seg + 1] - r0;
    const int acc = min(nr, bacc[seg] - r0 + 1);          // в кольцо идут только принятые
    const int kd = min(nr - 1, min(bseg[MAXM + seg], 7));  // lim сегмента и потолок блока
    pl[i] = DflSeg{seg, slot, svp[slot * 2] - acc, acc, nr, kd, svp[slot * 2], bacc[seg]};
}
```

`base = svp - acc` — первая позиция шага (проверка: `base + acc == svp`, а якорь блока стоит ровно
на `svp`, как и в одиночном пути: `dfl_block(otok_, acc_, posd_)`, flash_dfl.cuh:1393).

### 5.4 Инвариант вместо bind/reset: в кольцо пишутся только принятые строки

Сегодня `dfl_ctx` пишет в кольцо **все** `kv+1` строк шага, включая отвергнутые черновики, а
чистит их следующий `dfl_bind(keep = spos_)` (flash_dfl.cuh:1708-1712, комментарий на 991). Для
нескольких слотов это не годится: `keep` у каждого свой, и вызовов на шаг было бы ndfl.

Замена — маска по принятым строкам прямо в ядре: `k_accept_b` уже положил `bacc[s]`, а порядок в
графе такой, что драфтер идёт после accept (flash_batch.cuh:790 -> 812).

```c
// src/flash/flash_dfl.cuh:172-186 -> вариант на слот
__global__ void k_kv_ctx_slot(const float* kv, const bf16* kn, const float* inv,
                              const DflSeg* pl, int i, const DflSlot* sl, int l, int tags) {
    __shared__ float sh[4 + DHD];
    const int t = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const DflSeg g = pl[i];
    if (t >= g.acc) return;                     // <-- отвергнутые строки не попадают в кольцо
    const int p = g.base + t, row = p % RING;   // <-- позиция из плана, не из pos % TR
    const Ring ring = sl[g.slot].ring;          // <-- кольцо слота
    const float* pr = kv + (size_t)t * KVW;
    if (hh < DNKV)
        ring.k[l][((size_t)row * DNKV + hh) * DHD + d] =
            __float2bfloat16(head_norm_rope(pr[hh * DHD + d], kn, inv, p, sh, true));
    else
        ring.v[l][((size_t)row * DNKV + hh - DNKV) * DHD + d] =
            __float2bfloat16(pr[(DNKV + hh - DNKV) * DHD + d]);
    if (tags && hh == 0 && d == 0) ring.tag[row] = p;
}
```

Следствия:

* `ctx_pos` перестаёт быть нужен в горячем пути (только для cold/catch-up);
* `dirty`/`store`/`dfl_bind`/`dfl_copy`/`dfl_forget` остаются для одиночного пути (там ими пользуются
  `spec_launch:12581`, `dfl_prefill_end:1259`, `dfl_ext_end:1790`, `dfl_multi_end:1920`) и не трогаются;
* постусловие, которое надо проверять ассертом в отладке: после шага для каждого пишущего слота
  `min(tag) >= base - RING` и нет тега `>= apos`.

### 5.5 Цикл по сегментам и запись цепочки

```c
// src/flash/flash_batch.cuh:812 (вместо одного dfl_batch)
for (int i = 0; i < ndfl_; i++) {                       // ndfl_ — host, входит в ключ графа
    const int nr = k + 1;                                // стадии 1-2: у всех сегментов одинаково (k+1); стадия 3 — из ключа
    const bf16* src = d.tap + (size_t)i * MAXP * NT * DH; // страйд MAXP: адрес фиксирован на захвате
    gemv_w8_rows(d.fc, src, NT * DH, d.y, DH, nr, st_);
    k_rms<<<nr, RMS_T, 0, st_>>>(d.y, DH, d.hn, d.th);
    for (int l = 0; l < NL; l++) {
        gemv_w8_rows(d.L[l].kv, d.th, DH, d.kvp, KVW, nr, st_);
        k_kv_ctx_slot<<<dim3(nr, 2 * DNKV), 128, 0, st_>>>(d.kvp, d.L[l].kn, d.inv, d.fl, i, d.sl, l, l == NL - 1);
    }
    dfl_block(otok_, &d.fl[i].anchrow, &d.fl[i].apos, nullptr);   // сигнатура та же (flash_dfl.cuh:1180)
    k_dfl_chain<<<1, 32, 0, st_>>>(svt_, otok_, d.tok + 1, d.fl, i);
}

// [w64-dflpp] замена k_dfl_next_b (flash_dfl.cuh:1343-1350) на сегмент
__global__ void k_dfl_chain(int* svt, const int* otok, const int* dr, const DflSeg* pl, int i) {
    const DflSeg g = pl[i];
    int* v = svt + (size_t)g.slot * (MAXM + 1);
    v[0] = otok[g.anchrow];
    for (int j = 0; j < g.kd; j++) v[1 + j] = dr[j];       // kd <= 7, один поток
}
```

`dfl_block` берёт `anchor`/`acc`/`pos` указателями (flash_dfl.cuh:1180), поэтому `&d.fl[i].anchrow` и
`&d.fl[i].apos` подходят без правки сигнатуры: `k_set_tok(anchor, acc)` прочтёт
`otok[anchrow]`, а `k_qkv_block`/`k_attn` — `*pos`. Это самый дешёвый способ перевести блок на
сегмент: один и тот же код, разные указатели (адреса в `d.fl` фиксированы).

### 5.6 Где что исполняется

| узел | стадия 1a | стадия 1b/2 | почему |
|---|---|---|---|
| `k_dfl_plan` | eager после графа | в графе | адреса фиксированы, значения свежие |
| контекст-пасс по сегментам | eager | в графе | то же |
| `dfl_block` x ndfl | eager | в графе | доказано PP=1 (блок уже захватывался) |
| `k_dfl_chain` | eager | в графе | пишет `svt_`, читается следующим шагом в том же потоке |
| вход/выход слота, cold catch-up | host | host | редкие события, не на каждом шаге |
| ключ графа | — | `nseg`, `ndfl`, `k`, `rows`-вектор (стадия 3) | форма обязана совпадать с числом запусков |

### 5.7 Почему не «один блок на все сегменты» сразу

Блок на 8 строк на слот: чтобы посчитать ndfl блоков одним проходом, надо переписать `k_set_tok`,
`k_emb_block`, `k_qkv_block`, `k_attn`/`k_attn_mma` (по `apos` на группу строк и по кольцу на
группу), а главное — `k_select` (flash_dfl.cuh:642-699), который внутри блока последователен по
`j` и несёт `prow` по строке; для нескольких сегментов это двумерный цикл `j x s`. Это отдельная
работа на сотни строк в самых тонких ядрах. Поэтому: сначала ndfl последовательных блоков (замер),
потом — если замер скажет — батчинг строк (стадия 2b).

## 6. План по стадиям

Общее правило: каждый шаг за отдельным env, по умолчанию выключен, старый путь (C=1, PP=2)
не меняется ни на бит. `FLASH_DFLASH_PPC=0` — сегодняшнее поведение.

### Стадия 0. Базовая линия и инструментовка (без изменений поведения)

Объём: `dfl_dbg` (flash_dfl.cuh:1142-1179) переписать на per-slot (он читает `dfl_->ring` и
`ctx_pos` — после 2.2 это другое), печатать: `slot, seg, base, acc, kd, ring.tag[0..1], hash(tap-строк)`.
Плюс `FLASH_DFLASH_BENCH=200` на 20/20 (формат печати — flash_main.cpp:1551-1555), один и тот же
промпт в C=1.

Приёмка:

* C=1 PP=2 воспроизводит 94.4 % (edit) и 77.3 % (fresh) и 323.2 / 294.5 tok/s (WIDE64.md:396-401);
* зафиксировано `drafter pass X ms` и `8-row context pass Y ms` — это вход в решение стадии 2b
  (правило: если `X * ndfl > 0.25 * bgpu_last_` (flash_batch.cuh:1153), блок надо батчить).

Откат: не требуется (только логи).

### Стадия 1. Два слота, одинаковый k, без lookup

Объём (файлы:строки):

1. `flash_dfl.cuh:713-761` — `DflSlot`/`sl`/`slh`/`nslots`, кольца по 2.2 (2 шт.), `dfl_slot_enter`
   вместо `dfl_bind` для батчевого пути (2.3). `dfl_bind`/`store` не удалять.
2. `flash_dfl.cuh:66-78`, `1088-1112` — `k_tap_row_b` + `rseg_` в `k_bmeta` (flash_batch.cuh:14-30, 773),
   ветка `nseg > 1` в `dfl_tap`. Страйд `MAXP`, метка `dflrank` из метаданных шага.
3. `flash_dfl.cuh:172-186` — `k_kv_ctx_slot` (маска `acc`, кольцо слота, позиция из плана).
4. `flash_dfl.cuh:1363-1388` — `dfl_batch` -> `k_dfl_plan` + цикл по `ndfl_` (5.5). `dfl_batch`
   оставить для C=1 (он же — эталон).
5. `flash_batch.cuh:804-812` — гейт: `dfl_step2 = dfl_ && p_.last() && nseg == 2 && ndfl_ == 2 &&
   rows_i == k + 1 для обоих && !ragged && FLASH_DFLASH_PPC >= 1`. Иначе — сегодняшний путь.
6. `flash_batch.cuh:934-935` — в ключ добавить `ndfl_`; при `PPC=1` шаг запускается после
   `cudaGraphLaunch` (как PP=2), при `PPC=2` — внутри `batch_body` (стадия 1b).

```c
// гейт стадии 1 (flash_batch.cuh:804-812, черновик)
static const int ppc = env_int("FLASH_DFLASH_PPC", 0);
const bool dfl_s2 = dfl_ && p_.last() && nseg == 2 && k > 0 && m > 1 && !bragged_ &&   // bragged_: ragged из batch_launch:858
                    ndfl_ == 2 && ppc >= 1 && dfl_->nslots >= 2;
const bool dfl_s1 = dfl_ && p_.last() && nseg == 1 && k > 0 && m > 1 && env_int("FLASH_DFLASH_PP", 0) >= 2;

// в batch_body, ПОСЛЕ k_accept_b (flash_batch.cuh:790) и НЕ трогая ветку lookup (813):
if (dfl_s1) dfl_batch(m - 1, std::min(m - 1, 7), nseg, bseg_d_, bslots_[0]);   // как сегодня
else if (dfl_s2 && ppc >= 2) dfl_step_n();      // стадия 1b: host-цикл (5.5) внутри захвата

// в batch_launch, сразу после запуска графа (рядом с блоком PP=2, flash_batch.cuh:977):
if (dfl_s2 && ppc == 1) dfl_step_n();           // стадия 1a: тот же цикл eager, можно синкать/печатать
```

Приёмка стадии 1 (всё на 20/20, greedy, `--mtp-k 6`, фикстуры edit и fresh, c=2):

1. **Паритет**: 8/8 ответов побайтово равны MTP-арму и равны двум отдельным прогонам c=1 на тех же
   промптах. Это ловит любую ошибку «черновики одного слота уехали другому».
2. **Приём по слоту**: доля принятых на каждом слоте >= 0.9 от его же c=1 (edit 94.4 %, fresh 77.3 %),
   и |slot0 - slot1| <= 5 п.п. на одном и том же промпте. Второе — главный тест индексации:
   прогнать тот же промпт дважды, поменяв слоты местами; числа должны поменяться местами, а не
   разъехаться.
3. **Скорость**: c=2 tok/s >= 0.95 x MTP c=2 (WIDE64.md:396-401: 351.4 у MTP на fresh).
4. **C=1 не сломан**: edit/fresh в пределах шума от 323.2/294.5 tok/s и 94.4/77.3 %.

Если 1-3 проходят — стадия принята. Если паритет есть, а приём < 0.5 x ожидаемого — это состояние
кольца (не индексация): смотреть `ring.tag` вокруг якоря и `acc` в логе (стадия 0), сравнивать с
C=1-прогоном того же промпта. Если приём хорош, но скорость просела — стадия 1b (в граф) и затем 2b.

Откат: `FLASH_DFLASH_PPC=0` -> кольца не выделяются (`nslots = 0`), весь новый код спит, путь
`nseg == 1` остаётся байт-в-байт сегодняшним.

### Стадия 2. N слотов

Объём:

1. N = `min(FLASH_DFLASH_SLOTS, free-VRAM бюджет)`, ленивое выделение кольца на первом входе слота
   (`dalloc_try`, по неудаче — этот слот живёт на MTP); вытеснение давно не писавших колец в
   pinned store (старый `dfl_copy`) — только если N упёрлось в VRAM.
2. Пикер на слот: `dfl_pick(slot)` (flash_dfl.cuh:1425-1432) и `dfl_account` (1512-1600) уже
   per-slot (`dfl_sel_` — map по слоту); надо только звать их из батчевого пути и отдавать
   `skip`/`kd` в план. Записать `dfl_svk_[slot] = kd_s` (flash_batch.cuh:875), иначе `sv_load`
   поднимет чужое число.
3. `ndfl`/`rows`-вектор в ключе; гейт `nseg <= MAXM / (k + 1)` и `nseg <= nslots`.
4. (2b, если замер стадии 0 сказал) батчинг блока по строкам: `BLK * ndfl` строк, `pos`/`ring`/`anchor`
   по группам строк, `k_select` — двумерный. Это отдельный шаг с отдельной приёмкой.

Приёмка:

1. Паритет 4/4 при c=4 (тот же критерий, что стадия 1 п.1), на edit, repeat, fresh.
2. Приём при c=4 >= 0.9 x c=1 по каждому промпту; суммарно не ниже 0.95 x лучшего из {MTP c=4,
   DFlash2 c=1} — иначе смысла нет.
3. tok/s c=4 больше MTP c=4 (для Q35 64-строчной сборки ориентир — WIDE64.md:83: 733-810 tok/s
   на edit/repeat в lookup-армах; брать тот же стенд).
4. Время шага: `bgpu_last_` + `ndfl x X` не больше +0.5 мс к C=1-шагу; иначе — 2b.

Откат: `FLASH_DFLASH_SLOTS=2` (поведение стадии 1) или `PPC=0`.

### Стадия 3. Рваные строки и lookup

Объём:

1. Рваные строки: ключ графа по вектору `rows` (или хешу), сетка контекст-пасса по `r_s` (при
   равенстве — как сейчас). Квантование числа черновиков уже есть (`lkb::draft_rows(..., q)`,
   lk_budget.h:80-90) — использовать его, чтобы число форм не росло.
2. Конкуренция с lookup: порядок в графе уже правильный — `k_next_b` (flash_batch.cuh:800), затем
   драфтер (812), затем lookup (813-828). `k_lk_pick_b` пишет `svt_` последним (471-472) и там, где
   есть матч, затирает цепочку драфтера — то есть «lookup выигрывает» без всякого согласования.
   Оптимизация (не обязательна): не драфтить сегменты, у которых `rows_s > k + 1` — это ровно
   признак длинного lookup-черновика из прошлого шага (`blk_got_`, flash_batch.cuh:1180); так
   экономится блок. `nolk_d_` (825) для этого не годится: это флаг «lookup слота выключен»
   (flash_batch.cuh:465), а не «есть матч».
3. Catch-up: `DflSlot.tring` (TRS) + `dfl_catchup_slot` (3.4) на входе слота после MTP-серии;
   `cold` при разрыве > TRS - MAXP.
4. Адаптивная длина на слот: `k_dfl_emit` пишет длину в `em[EM_DFLK]` (flash_dfl.cuh:706-710),
   но в батчевом пути `em` = nullptr (1363-1370), а `bem_` имеет страйд `MAXM + 2` = 66 слов
   (flash_seq.cu:334) при `EM_DFLK = MAXM + 2 + 32` (flash.h:177) — слово длины не влезает в
   строку сегмента. Нужен отдельный `dflk_d_[ns]` + чтение в пикере.

Приёмка:

1. Паритет 4/4 на edit/repeat (там, где lookup реально срабатывает).
2. Приём комбинированного арма >= max(приём lookup-арма, приём DFlash2-арма) - 3 п.п. на том же
   промпте; число lookup-черновиков на шаг не упало больше чем на 10 %.
3. tok/s c=4 не ниже лучшего из двух армов (WIDE64.md:348-369: на edit оптимум W16, значит
   сравнение — на W16, а не на W60).

Откат: `PPC=2` (поведение стадии 2) — lookup-путь не тронут, драфтер просто не пишет в сегменты
с матчем.

### Сводка стадий

| стадия | что | критерий приёмки (число) | откат |
|---|---|---|---|
| 0 | логи + замер блока | C=1 94.4/77.3 %, 323.2/294.5 tok/s воспроизведены | — |
| 1a | 2 слота, eager после графа | паритет 8/8; приём каждого слота >= 0.9 x c=1; c=2 >= 0.95 x MTP | `PPC=0` |
| 1b | то же в графе | те же числа + отсутствие роста `bgpu_last_` | `PPC=1` |
| 2 | N слотов, пикер, (2b блок) | паритет 4/4 c=4; приём >= 0.9 x c=1; c=4 > MTP c=4 | `SLOTS=2` |
| 3 | рваные строки + lookup + catch-up | паритет 4/4; комбинированный >= max - 3 п.п. | `PPC=2` |

## 7. Риски

| # | риск | признак | что делать |
|---|---|---|---|
| 1 | Три источника черновиков в `svt_` (MTP `k_next_b`:800, драфтер `k_dfl_chain`, lookup `k_lk_pick_b`:825) | паритет ломается на первом же шаге с матчем | порядок фиксирован: accept -> MTP -> драфтер -> lookup, lookup пишет последним и выигрывает; тест — стадия 3 п.1 |
| 2 | Кольца не влезли в VRAM (`dfl_agree` снимет драфтер со всех карт, flash_dfl.cuh:1819-1825) | в логе `drafter does not fit` | кольца только `dalloc_try`, N понижается до 1; первое кольцо — обязательное, остальные опциональные |
| 3 | Захват графа замораживает host-указатель | приём 0.3 %, как у PP=1 | запрет на host-состояние внутри `batch_body`: всё через `d.fl`/`bseg_d_`; счётчик шагов на device против host (как `[dflbatch] call N` в 1376-1387) |
| 4 | `2 x ndfl` allgather на шаг (flash_dfl.cuh:1221-1234) | рост `bgpu_last_` на TP2 | один allgather на все блоки (общий буфер `pairs`, `tokg`), стадия 2b |
| 5 | Расхождение `ndfl`/`cold` между рангами (разные графы -> висяк) | зависание на коллективе | `cold`/`ndfl` только из общих величин (`svpos_`, `rows`, `lims`), никогда из свободной VRAM |
| 6 | Нарушен инвариант «нет тега выше якоря» (какой-то путь пишет мимо маски) | приём падает на 2-3-м шаге слота, `dfl_dbg` показывает тег > apos | ассерт-ядро в отладке (`FLASH_DFLASH_PPC_DEBUG=1`): один поток на слот, печатает первый тег > apos |
| 7 | `dfl_dbg` после per-slot читает не то | мусор в логах | переписать в стадии 0, до любых правок |
| 8 | Документы расходятся с кодом: `docs/CHECKPOINT.md` говорит «гейт `flash_dfl.cuh:796`, батчевый шаг не зовёт `dfl_block`» | — | верить коду: гейт 800-801, вызов 812 |
| 9 | Сплит не 20/20 (например 23/17) — слой 20 на стадии 0, драфтер не грузится (800-801) | в логе `a tap layer is on an earlier stage` | C>1 в этом плане только на 20/20; транспорт tap-строк — отдельная работа (WIDE64.md:314-317) |
| 10 | Стоимость блока неизвестна до замера | — | стадия 0 обязательна; решение о 2b — по правилу 25 % от `bgpu_last_` |

## 8. Не проверено

* Фактическое время блока и контекст-пасса. Формат печати есть (flash_main.cpp:1551-1555:
  `drafter pass %.3f ms, 8-row context pass %.3f ms`), чисел в документах нет; таблица стоимостей
  (flash_dfl.cuh:1056-1060) даёт только полный шаг: 6.80 мс при k=2 против 6.63 мс MTP (1 карта),
  то есть доля драфтера ~0.2 мс — но это оценка «сверху вниз», а не замер блока.
* Что захваченный `cudaMemcpyAsync` из pinned `bseg_h_` (flash_batch.cuh:767) переигрывается с новыми
  значениями. Это **выведено из кода**: `slots`/`lims`/`rows`/`srow` меняются каждый шаг
  (flash_pp.cpp:1159-1170, flash_batch.cuh:889) и батчевые шаги при этом работают. Явного
  комментария в коде нет; в стадии 0 стоит поставить счётчик (device-счётчик шагов против host).
* Что `spec_launch` не зовётся на PP-стадии: его dfl-ветка (flash.cu:12570-12619) выходит **до**
  `CHECK(!p_.pp())` (12624), то есть сама себя не защищает. По коду PP идёт через `ppb`
  (flash_capi.cpp:8434), но явной гарантии в самом `spec_launch` нет.
* Что два allgather в одном захваченном графе (на сегмент) безопасны — сегодня доказывается только
  один на шаг.
* Стоимость `dfl_bind` сегодня: оценка 21.6 МБ на смену слота (два кольца по 10.82 МБ,
  flash_dfl.cuh:1674-1705) при пропускной способности PCIe стенда — не профилировалась.
* Влияние `TRS` и `FLASH_DFLASH_COLDMIN` на приём: 256 и 256 — предложенные дефолты по порядку
  величины (треть окна 2048), не из замера.
* Цена per-step D2H в PP=2 — не профилировалась (WIDE64.md:417-418).
* Поведение при `sampling_`/`bsamp_` в одном батче с драфтером (послотовый сэмплинг уже есть,
  flash_batch.cuh:930-932): черновики попадают в строки следующего шага, сэмплинг идёт по строкам
  текущего, конфликта быть не должно — но не проверялось.
* Паритет при C > 2 на реальном c=8 (в плане — c=4).

