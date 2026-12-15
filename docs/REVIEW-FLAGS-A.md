# REVIEW-FLAGS-A — безопасность фичефлагов широкорядного пути

**Объект:** worktree `/home/aleksei/Projects/homelab/ai/qengine` (HEAD `b39ac33` + незакоммиченные правки `src/flash/flash_batch.cuh`, `src/flash/flash_dfl.cuh`, `src/flash/flash_pp.cpp`, `server/app.py`) — это дерево и собирается в образ.
**База «до изменения»:** `68e7021` (merge upstream 2.3.0). `git diff 68e7021 -- src/flash src/lk_budget.h`: 12 файлов, +1182/−134; `server/app.py` +75.
**Метод:** статический разбор кода и diff, сверка с контрактами `server/qe_capi.h` и `server/engine.py`. GPU-прогонов не делал; где для вывода нужен запуск, это помечено. Все `file:line` — по worktree на момент ревью.

## 0. Резюме

Итог: **4 БЛОКЕРа** (Б-1…Б-4), **7 рисков** (Р-1…Р-7), **8 замечаний** (З-1…З-8).

1. **Б-1:** валидная комбинация флагов роняет сервер рантайм-`CHECK`'ом в `Worker::moe()`: `FLASH_MOE_G=0` или `FLASH_ROUTE=2` при шаге 33..64 ряда. Это не ассерт отладки — это общий код; на Q35 lookup включён по умолчанию (`FLASH_BLK_HI=12`), поэтому на TP уже 4 слота при kb=2 дают 4×9=36 рядов — без единого «широкорядного» флага.
2. **Б-2:** при `FLASH_PPB_PERSIST=0` (документированный «старый» режим раундов) и `FLASH_PP_LOOKUP=1` `qe_step_batch` пишет токены за границу 64-int слота выходного буфера: `out[i*64+t]` без клампа (кламп есть только в другой ветке — `ppb_apply`), а лимит накопления поднят 64→128.
3. **Б-3:** `FLASH_HC_DEC_MAX < m` вместе с `FLASH_HCW=1` теряет отложенное обновление остатка (`ypend_`): условие `flush_y` осталось от старого тождества `hcs == (m <= MAXM)`, а `MAXM` стал 64. Неверные логиты без единого CHECK.
4. **Б-4 (системный):** правило «флаг OFF = старый код» для этого изменения невыполнимо: `MAXM 32→64`, `MAXP 17→64`, `IDX_TAIL 32→128`, `kLkWords 32→65`, 64-битные маски guard'а, `k_bmeta` на 64 потока, `NT_LAUNCH` 5..8, динамическая smem у `k_moe_dn_g`, split'ы 33..64 в `gemv_w16/w8/w4h` — всё вне флагов. Даже со всеми флагами OFF бинарь — не `68e7021` (§5, таблица).

**Худшая комбинация:** `FLASH_MOE_G=0` (или `FLASH_ROUTE=2`) + широкий шаг >32 рядов (TP: 4 слота + дефолтный Q35 lookup; PP: 8 слотов, или `FLASH_PPB_GROUPS=1`, или LMAX≥16 при 2 сегментах) → `CHECK(nt <= 4)` → abort процесса посреди генерации. Второе место: `FLASH_PPB_PERSIST=0 + FLASH_PP_LOOKUP=1 + FLASH_PPB_ROUNDS=8` при n≥2 (или `FLASH_BLK_LMAX≥16` при n≤2) → перезапись соседних слотов/выход за `_bout`.

## 1. БЛОКЕР

### Б-1. Рантайм-`CHECK` в `moe()`: `FLASH_MOE_G=0` / `FLASH_ROUTE=2` + шаг > 32 рядов

**Комбинация:** `FLASH_MOE_G=0` ИЛИ `FLASH_ROUTE=2`, плюс любой батчевый шаг 33..64 ряда. Самый короткий путь — TP: Q35 lookup включён по умолчанию (`FLASH_BLK_HI=12`, `FLASH_BLK_LMAX=8`), 4 слота при kb=2 дают 4 сегмента × 9 = 36 рядов (`per = MAXM/(kb+1) = 21`, все 4 в одной группе). PP: 8 слотов при дефолтных 2 группах (4×9=36), либо `FLASH_PPB_GROUPS=1` с 4 слотами, либо 2 сегмента при `FLASH_BLK_LMAX≥16` (2×17=34). Дополнительно `FLASH_ATTN_CHUNK=1` / `FLASH_MOE_DN_FX=1` включают второй `CHECK` (flash.cu:8605) в хвостовом пути.

```
src/flash/flash.cu:8498-8499
    static const int gmin = env_int("FLASH_MOE_G", 9);
    const bool grouped = gmin > 0 && m >= gmin && m > 1 && ... && rv != 2;
src/flash/flash.cu:8563
        CHECK(nt <= 4, "FLASH_MOE_G=0 / FLASH_ROUTE=2 MoE paths handle at most 32 rows (m = %d); keep grouped routing", m);
src/flash/flash.cu:8605
        else CHECK(false, "FLASH_MOE_DN_FX handles at most 32 rows (m = %d): the fixed-point down-projection is an", m);
```

**Механика.** `MAXM` стал 64 (flash.h:172), `FLASH_MOE_G=0`/`FLASH_ROUTE=2` уводят в негруппированный путь, а `moe_wf` (WF 1/4/5 — это и есть NF4/INT6/kf-слои деплоймента) умеет только NT 1..4 = 32 ряда. Раньше `MAXM=32` делал состояние недостижимым; теперь это единственная защита, и она — abort. В хвостовом пути (`L.wf=0`, а также все слои в не-QE_Q35 `libqflash`) float-ветка использует `NT_LAUNCH`, который теперь инстанцирует 5..8 и 64 ряда обрабатывает; но при `dn_fx_=1` там свой `CHECK` (8605).

**Почему это БЛОКЕР:** один образ, два разных исхода для одного env: на `libqflash` (Qwen4-35B — это `libqflash_q35`, профиль `server/model_profile.py:125`) комбинация валит сервер, на `libqflash_q35` с INT6-слоями — тоже валит, а на не-Q35 сборке — «работает». Никакого текста в логе, кроме CHECK.

### Б-2. Выход за 64-int слот `qe_step_batch` (`FLASH_PPB_PERSIST=0` + `FLASH_PP_LOOKUP=1`)

**Комбинация:** `FLASH_PPB_PERSIST=0` + `FLASH_PP_LOOKUP=1` + любой набор, где `R × rows > 64`: (а) `FLASH_PPB_ROUNDS>=8` при n≥2 (или `FLASH_PPB_ROUNDS1>=8` при n=1) и дефолтном `FLASH_BLK_LMAX=8` (rows=9, R=8 → 72); (б) `FLASH_BLK_LMAX>=16` при вызове с n≤2 (rows=17, R=4 → 68); (в) `FLASH_BLK_LMAX>=32` при n=1 (R1=2 → 66). Все флаги валидны; PERSIST=0 — это ровно «раунды на вызов, как раньше».

```
src/flash/flash_capi.cpp:8020-8021
    static const bool persist_env = env_int("FLASH_PPB_PERSIST", 1) != 0;
    static const bool persist = persist_env;
src/flash/flash_capi.cpp:8114,8118
    static const int R0 = std::max(1, env_int("FLASH_PPB_ROUNDS", 4)), R1 = std::max(1, env_int("FLASH_PPB_ROUNDS1", 2));
    const int R = e->pfs.empty() ? (nr == 1 ? R1 : R0) : 1;
src/flash/flash_capi.cpp:8138   (было 64 до этого изменения)
        return !eos && ... && (int)toks[j].size() + kb + 1 <= 128;  // [w64]
src/flash/flash_capi.cpp:8215-8216
        for (size_t t = 0; t < toks[j].size(); t++) out[i * 64 + t] = toks[j][t];
        cnt[i] = (int)toks[j].size();
```

**Контракт, который это ломает:** `server/qe_capi.h:98-99` — «out[i * 64 ..] gets cnt[i] tokens of slots[i] (n <= 32)»; `flash.h:173-174` — `kMaxStepOut = 64`; `server/engine.py:215` — `self._bout = (ctypes.c_int * (32 * 64))()`, а `step_batch` режет `self._bout[i*64 : i*64 + self._bcnt[i]]`.

**Арифметика.** В раундовой ветке `rr[i]` = ряды из `brows()` (≤ 1+`cap(MAXM, n, kb)`, квант Q=4), за раунд принимается не больше `rr[i]` токенов, `cont()` разрешает продолжать до 128. При kb=2, LMAX=8, n=4: `cap`=13 → rows=9; R=8 → 72. При n=2 и LMAX=16: `cap`=30 → rows=17; R=4 → 68. При n=2 и LMAX=48: rows=29; R=4 → 116. `out[i*64+t]` при t≥64 затирает следующий слот (тихо подменяет текст чужой последовательности), а у последнего слота (i=31) — пишет за массив `_bout` (C-level OOB ctypes-массива). `*cnt` > 64 ломает и чтение на стороне Python.

**Почему не поймано:** в этом же изменении кламп `kMaxStepOut` добавили, но только в `FE::ppb_apply` (flash_capi.cpp:860-864, bg-путь). Раундовая ветка (`ppb_step`) осталась с сырой записью, а лимит 64→128 (8138) расширил окно.

### Б-3. `FLASH_HC_DEC_MAX < m` + `FLASH_HCW=1`: потерянный остаточный апдейт (тихо неверные логиты)

**Комбинация:** `FLASH_HC_DEC_MAX=32` (или любое < m) + `FLASH_HCW=1` + шаг m в (`hc_dec_max`, 64].

```
src/flash/flash.cu:7082-7083
    static const int hc_dec_max = env_int("FLASH_HC_DEC_MAX", MAXM);  // [w64] experiment: decode-HC row ceiling
    const bool hcs = hcs_ && w.uq && m <= hc_dec_max;
src/flash/flash.cu:7094-7095
    if (!hcs && (m > MAXM || !fuse || !R2_)) flush_y(m);
    if (w.uq && m > hc_dec_max) {   // prefill HC: hcd_pf2 / k_hc_mid_pf / hcu_rows
src/flash/flash.cu:7291
    ypend_ = true;  // R_i += inj_i * y: applied by the next HC read (fused) or flush_y
```

**Механика.** Условие `m > MAXM` в 7094 — остаток старого тождества `hcs == (m <= MAXM)`. Теперь `hcs` зависит от `hc_dec_max`, а `MAXM=64`, поэтому `!hcs` уже НЕ означает `m > MAXM`. При `FLASH_HCW=1` (`fuse=1`) и непустом `R2_` `flush_y(m)` не вызывается; ветка 7095 (prefill HC) вообще не читает `y_`/`ypend_`, а `hcu_rows(..., R_, ...)` добавляет к `x_` невозобновлённый `R_`. Один или несколько рядов получают неверные активации; `ypend_` применяется позже, когда уже не нужен.

**Почему БЛОКЕР:** это тихо неверный вывод в серверном пути; ни CHECK, ни лога. Единственная защита — `FLASH_BATCH_INVARIANT`, который отказывает `hcm < MAXM` (flash.cu:474), но только если включён.

### Б-4. Правило «OFF = старый код» невыполнимо: широкорядная обвязка вне флагов

В бинарь без единого флага попали:

| что | где | следствие |
|---|---|---|
| `MAXM 32→64` | `flash.h:172` | батчевый шаг теперь до 64 рядов, группировка TP (`per = MAXM/(kb+1)`) другая |
| `MAXP 17→64` | `flash.h:248` | +MAXP к резерву KV на слот (`flash_capi.cpp:1207,3081,3124,3140`), buffers `conv_pend/rec_pend/ple_pend` ≈3.8× (`flash.cu:3403-3408`), `last_chunk` в `flash_main.cpp:1585` |
| `IDX_TAIL 32→128` | `flash.h:141` | буфер `ik_tail_` ×4, другое алиасинг-поведение индексных ключей |
| `kLkWords 32→65` | `flash.h:2482` | allgather lookup-результата 65 слов на ранг (`flash.cu:12555`) |
| guard-маска 32→64 бита | `flash.h` (`nf_*`, `take_nf`), `flash_pp.cpp:939,1281`, `flash_capi.cpp:757,8268` | новый тип и маски во всех потребителях |
| `NT_LAUNCH` 1..8 | `flash.cu:402-410` | инстанцируются `k_*` на 5..8 NT для всех путей |
| `k_moe_dn_g` static→dynamic smem | `flash_kernels.cuh:6963,6969`, `flash.cu:2717-2733` | при `FX=false` 32 KiB, при `FX=true` 64 KiB на каждый launch, даже при флагах OFF; occupancy другая |
| `k_jobs`/`k_jobs_p` 2 прохода | `flash_kernels.cuh:5903,6041` | новый код в общем роутинге (для m≤32 результат тот же) |
| `k_bmeta` 32→MAXM потоков | `flash_batch.cuh:773` | новый код общего батчевого шага |
| `gemv_w16/w8/w4h` split 33..64 | `kernels/gemv.cu:2006-2011,1724-1730,1913-1923` | новое ветвление в общем GEMV |
| `k_lk_scan*` совпадения до 63 | `flash_kernels.cuh:7281,7307,7340`, `flash_batch.cuh:391,420,459` | длиннее матчи (нужны для LMAX>32) |
| `k_argmax_conf_final` 32/64 потока | `flash.cu:9269` | зависит от m, но поток-на-ряд — безопасно |

Вывод: ни один флаг не может вернуть `68e7021`. Чтобы правило выполнялось, нужен либо `MAXM/MAXP=32` как compile-time вариант (`-DFLASH_MAXM=32`, отдельная сборка), либо явный `FLASH_MAXM` env, читаемый до аллокаций — иначе «OFF» любого флага всё равно едет на 64-рядной машинерии.

## 2. Риск

### Р-1. `FLASH_BLK_L0` × `FLASH_BLK_Q`: L0 меньше кванта навсегда выключает long lookup

```
src/lk_budget.h:82-90
inline int draft_rows(int blk, int kb, int cap, int room, int l0cap, int q) {
    int L = std::min(blk, cap);
    if (l0cap > 0) L = std::min(L, l0cap);
    ...
    L = L / qq * qq;
    return L <= kb ? kb : L;
}
src/flash/flash_capi.cpp:8432-8434
    const int l0cap = l0 > 0 ? (q.blk_full ? std::max(l0, 2 * q.blk_last) : l0) : 0;
```

`FLASH_BLK_L0=1..3` при дефолтном `FLASH_BLK_Q=4` (и kb=2) даёт `L=floor(L0/4)*4=0 ≤ kb` → всегда обычный шаг; `q.blk_full` не станет true, `l0cap` не вырастет, слот никогда не возьмёт длинный шаг. Тот же эффект у `FLASH_BLK_LMAX=1..3`. То есть маленькое положительное значение L0 не «осторожно включает», а **выключает** long lookup, который на Q35 включён по умолчанию (`FLASH_BLK_HI=12`). Ни лога, ни CHECK.

### Р-2. `FLASH_PPB_EVROWS=1` (дефолт) обходит `FLASH_BLK_L0`/`FLASH_BLK_Q`/`cap`, а `FLASH_PPB_AHEAD`/`FLASH_PPB_EVCEIL` молча задают ширину

```
src/flash/flash_pp.cpp:1186
        static const bool evrows = env_int("FLASH_PPB_EVROWS", 1) != 0;
src/flash/flash_pp.cpp:1198-1204
                int m = b.blks.empty() ? std::max(0, b.rows - 1) : std::max(0, b.blks.back());
                if (b.rem > 0) m = std::min(m, std::max(0, b.rem - 1));
                m = std::min(m, std::max(0, std::max(bk_ + 1, 64 / std::max(1, b.ahead)) - 1));
                mt[i] = std::min(m, MAXP - 1);
src/flash/flash_pp.cpp:1215-1219
            static const int evceil = env_int("FLASH_PPB_EVCEIL", 0);
            const int ceil_rows = evceil > 0 ? evceil : lkb::row_ceiling(MAXM, n, bk_);
            ...
            lkb::alloc_rows(mt.data(), vl.data(), bk_, n, MAXM, g.currows.data(), ceil_rows);
```

EVROWS берёт `b.blks.back()` — это device-L из `k_lk_pick_b`, ограниченный только `blk_lmax`, а не L0/`cap`/`q`; затем планирует по своей «value»-модели (32/16). Итог: на PP-группах (n>1) `FLASH_BLK_L0` и `FLASH_BLK_Q` не действуют; ширина неявно урезается `64/ahead` (при `FLASH_PPB_AHEAD=8` — не более 8 рядов, при 1 — до 64 рядов), а `FLASH_PPB_EVCEIL` больше `64/ahead-1` мёртв. В комментарии 1202 это признано, но флаги друг друга не проверяют.

### Р-3. `FLASH_ROUTER_KS`/`FLASH_KS_MIN_ROWS` × широкие ряды: арифметика роутера меняется на границе 32

```
src/flash/flash.cu:8512-8514
    static const int rks = std::clamp(env_int("FLASH_ROUTER_KS", 2), 1, 4);
    static const int ksmin = env_int("FLASH_KS_MIN_ROWS", 17);
    if (L.router8.q && rks > 1 && !dn_fx_ && in_batch_ && bnseg_ >= 2 && m >= std::max(9, ksmin) && m <= 32 && ...)
src/flash/flash_batch.cuh:545-551
    static const int qkp = env_int("FLASH_DN_QK", 9);
    static const int ksmin = env_int("FLASH_KS_MIN_ROWS", 17);
    const int abn = qkp > 0 && !dn_fx_ && bnseg_ >= 2 && m >= qkp && m >= ksmin && m <= MAXM ? abks : 1;
```

Роутерный split-K включается только до 32 рядов (guard добавлен в этом изменении), а DeltaNet a/b split — до `MAXM=64`. Один и тот же ряд в шаге на 17..32 ряда и в шаге на 33..64 ряда получает разный порядок суммы роутера (`rks`=2 по умолчанию при `m≥17`, `bnseg≥2`), т.е. дефолтный путь теперь имеет числовой разрыв на m=32, которого не было при `MAXM=32`. Плюс `FLASH_KS_MIN_ROWS>32` молча убивает роутерный split целиком, продолжая включать DeltaNet-split на 33..64 — один флаг с двумя разными потолками.

### Р-4. `FLASH_ATTN_CHUNK`/`FLASH_MOE_DN_FX` молча отключают `FLASH_ROUTER_KS` и `FLASH_DNAB_KS`

```
src/flash/flash.cu:3572
    dn_fx_ = batch_invariant() ? 1 : env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0));  // [binv]
```

Достаточно `FLASH_ATTN_CHUNK=1` (флаг про attention), чтобы `dn_fx_=1`; тогда оба `!dn_fx_`-условия (роутер и DeltaNet) выключают split-K. A/B вида «`FLASH_ROUTER_KS=4` при `FLASH_ATTN_CHUNK=1`» измеряет не то, что названо; лога нет. То же делает `FLASH_BATCH_INVARIANT=1`.

### Р-5. В persistent-пути возврат `ensure_region` игнорируется (в раундовом — проверяется)

```
src/flash/flash_capi.cpp:8034-8036
            const int rw = pplk ? std::max(kb + 1, e->W[0]->blk_lmax() + 1) : kb + 1;
            const int need = std::min(e->ctx, dp + (ah + 1) * rw + 2);
            e->ensure_region(run[j], need, prot);
src/flash/flash_capi.cpp:8124
        if (!q.noahead && need <= e->ctx && e->ensure_region(run[j], need, prot)) rmax[j] = std::min(R, 64 / (kb + 1));
```

Регион резервируется под `(ah+1)*rw` рядов (ahead × максимальная ширина), но в persist-ветке неудача не обрабатывается: `bg_run` всё равно запускает до `ahmax` шагов, а `bg_after_step` проверяет `b.room` против плана вызывающего (который EVROWS/`L0` мог расширить). Если `ensure_region` не смог (конец ctx / давление VRAM), KV-запись может уйти за регион: `bg_after_step` проверяет `b.room` против `b.rows` вызывающего, а не против фактических `g.currows`, которые EVROWS расширил. Нужен запуск/инструментовка, чтобы подтвердить достижимость; но это единственный непроверенный резерв на широком пути.

### Р-6. `FLASH_BATCH_INVARIANT`: abort на «значениях по умолчанию» и на значениях эпохи MAXM=32

```
src/flash/flash.cu:463-467
        if (env_set("FLASH_ATTN_CHUNK") && !env_int("FLASH_ATTN_CHUNK", 1))
            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_ATTN_CHUNK=0: unset it, ...");
        if (env_set("FLASH_MOE_DN_FX") && !env_int("FLASH_MOE_DN_FX", 1))
            CHECK(false, "FLASH_BATCH_INVARIANT=1 with FLASH_MOE_DN_FX=0: unset it, ...");
src/flash/flash.cu:470,474
        if (rgm > 0 && rgm <= MAXM) CHECK(false, "... FLASH_ROWS_GEMV=%d (1..%d) ...");
        if (hcm < MAXM)           CHECK(false, "... FLASH_HC_DEC_MAX=%d (< %d) ...");
src/flash/flash.cu:506
static const int g_rows_min = batch_invariant() ? MAXM + 1 : env_int("FLASH_ROWS_GEMV", MAXM + 1);
```

Три проблемы: (а) конфиг, который **явно** пишет дефолты `FLASH_ATTN_CHUNK=0`/`FLASH_MOE_DN_FX=0`, валит процесс при загрузке библиотеки (static-init `g_rows_min`), хотя 0 — документированный дефолт; (б) значения 32-рядной эпохи (`FLASH_HC_DEC_MAX=32`, `FLASH_ROWS_GEMV=33`) теперь тоже abort; (в) список отказов неполон против обещания «every row-count-dependent choice»: `FLASH_HCDX` (7125, переключается на `m>=9`) и `FLASH_DN_QK` (545, на `m>=qkp`) по-прежнему зависят от m и не проверяются; `FLASH_HCW` (7083, fused vs flush) от m не зависит, но и его арифметическая разница не проверяется/не документирована; `FLASH_ROUTER_KS`/`FLASH_KS_MIN_ROWS` не отказываются, а молча нейтрализуются через `dn_fx_=1`.

### Р-7. `FLASH_BLK_LMAX` покрывает только батчевый путь, `FLASH_BLK_HI` на Q35 включён по умолчанию

```
src/flash/flash_seq.cu:345,348
    blk_hi_ = env_int("FLASH_BLK_HI", 12);
    blk_lmax_ = std::clamp(env_int("FLASH_BLK_LMAX", 8), 0, MAXP - 1);
src/flash/flash.cu:3803
    lk_lmax_ = env_set("FLASH_LK_LMAX") ? std::min(MAXP - 1, env_int("FLASH_LK_LMAX", 16)) : 16;
```

`FLASH_BLK_HI=12` на Q35 — это «фича включена по умолчанию»; её OFF требует явного `FLASH_BLK_HI=0`. `FLASH_BLK_LMAX` управляет только батчевым путём; одиночный путь читает `FLASH_LK_LMAX` (по умолчанию 16, а кламп расширен тем же `MAXP` до 63) — одним флагом ширину не задать. Сам флаг в ревью-скоупе, его twin — нет.

## 3. Замечания

**З-1. `QE_CORPUS_FILE` без `FLASH_CORPUS>0` — тихий no-op.** Кольцо корпуса на GPU существует только если `FLASH_CORPUS>0` на init (`flash.cu:3807,3825-3828`), а `Worker::corpus_add` сразу выходит при `!cd_` (`flash.cu:12562`). Python читает `QE_CORPUS_FILE` позже (`server/app.py:540`) и печатает `[corpus-file] loaded %d answers` (`app.py:551`), хотя токены никуда не попали; бюджет `0.7*FLASH_CORPUS` при 0 заменяется на 4M (`app.py:543`). Это классический «флаг прочитан слишком поздно — буфер уже решён».

**З-2. `FLASH_CORPUS_SCAN` игнорируется одиночным путём.** `k_lk_scan_c` запускается без окна (`flash.cu:12543`), окно есть только у батчевого `k_lk_scan_c_b` (`flash_batch.cuh:829`, `lkb::scan_win`). Значение >`ccap` там клампится, здесь — нет.

**З-3. `FLASH_PPB_EVCEIL` мёртв в трёх случаях:** `FLASH_PPB_EVROWS=0`, группа из одного сегмента, `evceil > 64/ahead-1`; ниже `kb+1` он не «поднимается до kb+1», как обещает комментарий `lk_budget.h:300` (эффект тот же — base, но код и комментарий расходятся).

**З-4. У `FLASH_PPB_AHEAD` нет OFF:** `max(1, env_int(...))` (`flash_capi.cpp:8024`), т.е. 0 = один шаг, а не выключено. Зато флаг приобрёл новое значение — потолок ширины EVROWS (`64/ahead`), описанный только комментарием 1202.

**З-5. `FLASH_BLK_CLAMP*` в дереве нет.** `grep -rn "BLK_CLAMP" .` не находит ничего ни в `src/`, ни в `server/`, ни в docs/bench. Семейство флагов из задания не реализовано (или переименовано); ревьюить нечего — это надо явно зафиксировать в задании.

**З-6. m-зависимые переключатели вне списка инварианта:** `FLASH_HCDX` (`flash.cu:7125`, `m>=9`), `FLASH_DN_QK` (`flash_batch.cuh:545`, `m>=qkp`), `FLASH_HCW` (`flash.cu:7083`), блок `k_bmeta` = MAXM (`flash_batch.cuh:773`), `k_argmax_conf_final` 32/64 (`flash.cu:9269`). Сейчас часть из них бит-идентична или поток-на-ряд, но комментарий `batch_invariant()` обещает «every row-count-dependent choice» — обещание сильнее кода.

**З-7. У `FLASH_ATTN_CHUNK` второй потребитель в prefill:** `mmin = env_int("FLASH_PF_MULTI_MIN", env_int("FLASH_ATTN_CHUNK",0) ? w0.pf_sp_min() : 0)` (`flash_capi.cpp:7310`). Декодный флаг меняет планирование prefill; пре-существующее, но усиливает «один флаг — несколько смыслов».

**З-8. OFF-путь ресурсно не тот же (даже без флагов):** `dn_g_smem` 32/64 KiB на каждый launch (`flash_kernels.cuh:6963`, `flash.cu:2725-2732`), `kLkWords` 65 слов в allgather (`flash.cu:12555`), `MAXP`-резерв KV (+64 ряда на слот, `flash_capi.cpp:3124`), `IDX_TAIL` ×4, `MAXP`-буферы ≈3.8× (`flash.cu:3403-3408`), `kMaxBatchRows`-комментарий в `common.h:67` обещает «1 anchor + 64 drafts» = 65 рядов, хотя `MAXM/MAXP/kMaxBatchRows=64` (65 рядов сломали бы `gemv`-CHECK; реально драфтов ≤63).

## 4. Таблица по флагам

| Флаг | OFF-путь = 68e7021? | Защищённые пары | Вердикт |
|---|---|---|---|
| FLASH_BLK_LMAX | нет (кламп 16→63; 64-рядная обвязка) | с Q — нет; с EVROWS — нет | риск, дефолт-ON через HI на Q35 |
| FLASH_BLK_HI | нет (тот же бинарь; OFF=0 явный) | с LMAX/Q — формулы согласованы, но без предупреждений | риск (дефолт-ON) |
| FLASH_BLK_Q | нет (cap/MAXM изменены) | с L0/LMAX — квантование съедает малые значения; с EVROWS — игнорируется | риск |
| FLASH_BLK_L0 | нет | с Q — L0<Q мёртв; с EVROWS — обходится | риск |
| FLASH_BLK_CLAMP* | — | — | **флага нет в дереве** |
| FLASH_PP_LOOKUP | почти (при 0 lookup на PP выкл.), но новый raunds-путь/128 | с EVROWS/AHEAD/LMAX/PERSIST — нет | риск |
| FLASH_CORPUS* | почти (0 = нет ring) | с QE_CORPUS_FILE — QE без FLASH_CORPUS = no-op; SCAN только в batch | замечание |
| QE_CORPUS_FILE | нет (неточное «loaded N») | с FLASH_CORPUS — обязателен, не проверяется | замечание |
| FLASH_PPB_EVROWS | **нет, дефолт 1** | с L0/Q/AHEAD/EVCEIL — не проверяются | риск |
| FLASH_PPB_EVCEIL | нет (дефолт 0) | с EVROWS/AHEAD — мёртв | замечание |
| FLASH_PPB_AHEAD | нет (нет OFF; новый смысл) | с EVROWS — задаёт ширину | замечание/риск |
| FLASH_HC_DEC_MAX | **нет: дефолт = новый потолок 64** | с HCW — Б-3; с BATCH_INVARIANT — CHECK | БЛОКЕР (в паре) |
| FLASH_BATCH_INVARIANT | да в своих ветках, но не в обвязке | с HC_DEC_MAX/MOE_G/ROUTE — CHECK; с HCDX/DN_QK/HCW — нет | риск |
| FLASH_ATTN_CHUNK | да локально; но меняет MoE через dn_fx | с MOE_G + >32 ряда — CHECK; с ROUTER_KS/DNAB_KS — тихо выкл. | риск |
| FLASH_MOE_DN_FX | да локально | с MOE_G + >32 ряда — CHECK (8605) | риск |
| FLASH_ROUTER_KS | да локально | с границей 32/MAXM — Р-3; с dn_fx — выкл. | риск |
| FLASH_KS_MIN_ROWS | да локально | два потолка (32 роутер / 64 DeltaNet) — Р-3 | риск |

## 5. Что ещё отличается в бинаре при любом OFF (ответ на п.5 задания)

См. таблицу Б-4: `MAXM`, `MAXP`, `IDX_TAIL`, `kLkWords`, 64-битные guard-маски, `k_bmeta`, `k_jobs`, `k_moe_dn_g` (dynamic smem и layout), `NT_LAUNCH` 5..8, `gemv_*` split 33..64, `k_lk_scan` до 63, `k_argmax_conf_final` 32/64, `MAXP`-резервы KV и `*_pend`-буферы, `last_chunk` в `flash_main`. Плюс `kMaxBatchRows`-комментарий (`common.h:67`) обещает 65 рядов, что запрещено `MAXM/MAXP=64`.

Коммиты этого изменения, которые это внесли: `3b6a878` (64 ряда, dynamic smem), `5efbbc0` (row metadata 64, smem opt-in, lookup words), `1f85398` (ladder 8 tiles), `b550db4`/`6b4c232` (32-row ceilings: FX MoE, conf-head, router split-K), `329010e` (HC ceiling), `27c3cdc` (batch-invariant switch), `8a11c5b` (accept clamp).

## 6. Что рекомендуется (минимум для снятия БЛОКЕРов)

1. **Б-1:** либо расширить `moe_wf` до NT 5..8 для WF 1/4/5 (а не CHECK), либо запрещать `FLASH_MOE_G=0`/`FLASH_ROUTE=2` при `MAXM=64` на старте (не в рантайме), либо честно документировать, что эти флаги несовместимы с широкими шагами — тогда CHECK должен быть на init, а не посреди ответа.
2. **Б-2:** перенести кламп `kMaxStepOut` в `ppb_step` (симметрично `FE::ppb_apply:860-864`) и оставить `128` только для внутренней очереди; либо вернуть лимит 64 для раундовой ветки.
3. **Б-3:** заменить `m > MAXM` в `hc_read:7094` на `m > hc_dec_max` (или безусловный `flush_y(m)` при `!hcs` и `fuse`), плюс тест `FLASH_HC_DEC_MAX=32 FLASH_HCW=1` с 40 рядами.
4. **Б-4:** вынести `MAXM/MAXP` в compile-time вариант `-DFLASH_MAXM=32` (или env, читаемый до `alloc_*`) и прогнать весь набор флагов в обеих сборках: только так «OFF = old» станет проверяемым.

## 7. Ограничения этого ревью

- GPU-прогонов не было: арифметика достижимости Б-1/Б-2 — из кода и дефолтов (`FLASH_MAX_SEQS=4`, `--mtp-k 2`, `FLASH_BLK_HI=12` на Q35); для Б-2 нужен тест с `FLASH_PPB_PERSIST=0`.
- Не проверял `FLASH_BLK_CLAMP*` — флагов нет в дереве (З-5).
- Вне скоупа, но связано: `FLASH_LK_LMAX` (одиночный twin `FLASH_BLK_LMAX`), `FLASH_PPB_PERSIST`, `FLASH_PPB_ROUNDS`, `FLASH_PPB_GROUPS` — они участвуют в найденных комбинациях.
