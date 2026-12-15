# PREFILL-WIDE-DESIGN — широкий verify-раунд через prefill (seppia-style)

Дата: 2026-12-14 · `/home/aleksei/Projects/homelab/ai/qengine` @ `d60c098` (рабочее дерево с untracked docs других агентов) · только чтение кода, без сборки/GPU.
Вход: `docs/PLAN-WIDTH-128.md`, `docs/REVIEW-WIDTH-128-PLAN.md`, `docs/LEVER-SUFFIX128.md`, `docs/FORENSIC-EXTERNAL-128.md`, `docs/LEVER-SEPPIA.md`, `src/flash`.

**Короткий ответ.** 0.0201 мс/строка — наклон двух TTFT p50 (2000→8000), а не замер 128-строчного вызова. Цена раунда = C_pf + 128·b_pf; C_pf не измерен, по трём имеющимся числам выходит 12–48 мс (ориентир 20–40). Путь через prefill обходит decode-ядра (`NT_LAUNCH`, smem, `k_moe_gu_g`), но требует нового входа, per-row head кусками ≤64, снимка состояния (173 МиБ committed; 714 МиБ с pending — QFN) и rollback с replay; ~300–450 строк на прототип (с PP, server и lookup-драфтами ~450–700). Это дешевле MAXM=128 (400–700 строк, паритет 47–63 и так 0/4), но решать после прямого замера t(128).

## 1. Число 0.0201 — наклон, не цена раунда

- `bench/w64/pfcost.sh`: два прогона `agentload` (c=1, 1 слот, 6 задач, `FLASH_PAR=pp`, `FLASH_PP_LAYERS=23,17`), `--token-len` 2000 и 8000 → TTFT p50 205.9 и 326.7 мс. `slope=(326.7−205.9)/6000=0.02013` мс/токен; `intercept=205.9−2000·slope=165.7` мс. Это две точки p50, без CI, и не вызов `prefill_batch(n=128)`.
- VERDICT в скрипте вырожден: `(slope*128)/(slope*32)=4` всегда → «KILL (too expensive)» ничего не значит (PLAN-STATUS §35.2 сам это отмечает). Прямой замер LEVER §8 (по n через `prefill_batch`) не сделан; других замеров 128-строчного prefill в docs нет.
- Линейная модель даёт TTFT(128)≈165.7+2.6=168.3 мс: фикс-цена (очередь, staging, `ws_save`/`ws_ensure` ~70 МБ D2D/карта, launch, all-reduce, sync) на порядок больше наклона. Брать 2.6 мс как цену раунда нельзя.
- Другие числа того же класса: LEVER §4 — `f_w31` 2179 ток за TTFT 0.37 с ≈ 0.17 мс/ток (→128 ≈ 22 мс); `advanced.md:123` — 200→57 мс, 500→94 мс на 3 картах (наклон 0.123 мс/ток, →128 ≈ 48 мс); `FLASH_CKPT_TAIL` — один лишний prefill pass ≈ 50–80 мс. Коридор **~12–48 мс**; мерить надо t(n) на месте.
- Ориентир для дизайна: t(128) 20–30 мс. Гейт LEVER §8: `t(128) ≤ 25 мс` и `t(128)/t(32) ≤ 1.8` → строить; 25–40 — серо; >45 или ratio>3 — убить. Сравнение: decode-раунд 10.71+0.424·128=65 мс (`BENCH.md:124`), 33 строки = 16.8 мс.

## 2. Что уже есть в prefill-пути

- Входы (всё в `flash.cu`): `Worker::prefill` :9534 (один chunk), `Worker::prefill_batch` :11757 (n≤`pfbn_`, PP-совместим), `Worker::prefill_multi` :12066 (сегменты; `CHECK(!p_.pp())` :12068 — при PP не годится). Позиции непрерывные `pos..pos+n−1` через `batch_sel`/`cposh_` (:9588-9593, :11850): цепочка anchor+drafts ложится без нового кода; произвольных per-row позиций (tree) нет.
- Семейство ядер: `hc_read` при m>64 (`hc_dec_max=MAXM=64`) идёт в `mid`-ветку `hcd_pf2`/`hcu_rows` (:7107-7118, `flash_ycond.h:34-45`); `gdn`/`qsa`/`moe`/`ple` имеют `pf_`-ветки (:7305, :8311, :8632, …) без `NT_LAUNCH`/`k_moe_gu_g`/`MAXM`-смем. При m=128 условия `pf_ && mr>MAXM` (:7778, :7891, :7963, :8011) дают именно prefill-ядра; при m≤64 те же места уходят в decode-ветки.
- Выход — **не logits, а один int argmax последней строки**: `prefill_body` копирует 4 байта `pfh_out_` (:9400); `Worker::prefill` отдаёт `*out=pfh_out_[0]` (:9576); `prefill_batch` в конце делает `last_row_R` → `hc_read(mixer_,1)` → `head(1)` (:10429-10436) и `*out=pfh_out_[0]` (:11896). `prefill_multi` — только `end`-сегменты (:12180-12182). `logits_` = `[MAXM][vslice]` (`flash.h:2355`, alloc :3678) — 64 строки; `pairs_`/`pairs_all_`/`otok_` тоже `MAXM` (:3679-3686); `head` ограничен `kMaxBatchRows=64` (`gemv.cu:1724`), `kH4MaxRows=64` (`head4r.cuh:9`), `k_argmax_conf_final` — 64 потоков.
- Снимок: `cp_snap_init`/`cp_snap`/`cp_snap_free` (:11455-11528) — это D3 CP-чекпойнт: `CHECK(cp_peer_ && p_.ngpu==1)` (:11457), копирует `S, conv_hist, ple_hist, ik_tail` по слоям (:11466-11480) в `snap_`; `stepc_` в него не входит (`cp_ck_out` копирует отдельно :11357), pending-массивы тоже. Общий (не-CP) слой — `state_pieces_of(s, pend)`/`state_sizes_of` (`flash_seq.cu:100-128`, `flash.h:1368-1375`), `ws_save`/`ws_ensure` (`flash_seq.cu:401-410`). `cp_snap` для wide round не переиспользовать: он берёт снимок ПОСЛЕ mixer'а слоя внутри batch (mid-batch) и только при CP; нужен свой снимок ДО раунда.
- Pending: `Worker::prefill` кладёт `pfh_pos_[1]=prev_m_` (:9550), `prefill_batch` через тот же `batch_sel` — `cposh_[2c+1]=prev_m_` для первого chunk (:9591): если `prev_m_` выставлен, commit прошлых принятых строк происходит внутри prefill. После prefill `prev_m_=0` (:9580, :11908).

## 3. Что писать (по кускам)

| кусок | файл | строк |
|---|---|---|
| wide-режим `prefill_batch`: all-row `hc_read` + `head` кусками ≤64 | flash.cu | 70–110 |
| snapshot/restore: `state_pieces_of(true)` → D2D, pending, `stepc_`, `prev_m_` | flash.cu, flash.h | 70–110 |
| KV/room: `IDX_TAIL=256`, `room_or_pause`, `kv_inval`, урезание ширины | flash.cu, flash.h | 30–50 |
| capi: `qe_wide_step`, accept-scan, hist/pending/prev_m, device spec state | flash_capi.cpp | 100–160 |
| PP-ветка `PpEngine::prefill` + снимок на stage | flash_pp.cpp | 70–120 |
| lookup-драфты до 127 (S1-часть: `svt_`, `lk_`, `bdr_`, `em_`, match cap) | flash_seq.cu, flash.h, flash_batch.cuh | 50–100 |
| server gate + вызов нового API | server/engine.py | 20–40 |
| тесты/бенч (parity, pfcost) | bench/w64 | 40–80 |
| **итого** | | **прототип ~300–450; полный ~450–700 (+ тесты)** |

### 3.1 per-row logits/argmax — ~70–110 строк
- `prefill_batch` получает wide-режим (флаг/`out_rows`): после `trunk_batch` сделать финальный `hc_read(mixer_, n, false)` на все n строк (для 128 это `mid` → prefill HC; для кусков ≤64 принудительно держать `mid`, иначе `hcs` — другое семейство), затем `head(c, dst)` кусками c≤64 (2 прохода на 128): `x_=xb+off*H`, `dst=wotok_+off`, `logits_` уже 64 строки; после куска — host-read argmax и early-exit на первом несовпадении с черновиком. Полные logits 128 строк = 127 МБ (vslice 248,320) не нужны; `wotok_` +512 Б. `pairs_`/`otok_` остаются ≤64; `nf`/`take_nf` 64-битную маску либо не звать (greedy-гейт), либо расширить на 2 слова. `sampling_`, `con_`, `ban_any_` в wide-режиме запрещены.
- Семантика приёмки: `vtok_[0]=q.pending`, `vtok_[1..k]` — черновики; `otok[r]=argmax` строки r; `a` — число принятых черновиков (цикл как `k_accept`), `cnt=a+1` эмитится; состояние после wide-раунда должно быть после строк 0..a (a+1 строк), т.е. после `vtok_[0..a]`; полный accept a=k → состояние уже верное. `q.hist`: push `q.pending`, затем `em[0..cnt−2]`; `q.pending=em[cnt−1]`; `prev_m_=0`. Для следующего decode-шага обнулить/переустановить device-состояние spec (`vtok_`, `hist2_`, `posd_`) — сейчас это делает `k_accept`/`spec_finish`.

### 3.2 snapshot/rollback — ~70–110 строк
- Снимок: `state_pieces_of(slot, true)` (committed + `conv_pend`/`rec_pend`/`ple_pend` + `stepc_`) → `dalloc`-буфер (1 раз) → D2D copy; записать `prev_m_` и длину `hist`. Размеры: committed (`pend=false`) QFN 49×3,702,784=173 МиБ / Q35 41×2,555,904=100 МиБ; с pending (нужен после decode-шага, т.к. `prev_m_` — принятый префикс) QFN ≈714 МиБ / Q35 ≈429 МиБ. Арифметика QFN: на слой S 3,145,728 + conv_hist 122,880 + ple_hist 368,640 + ik_tail 65,536 = 3,702,784; pending + conv_pend 2,621,440 + rec_pend 6,340,608 + ple_pend 2,621,440 = 11,583,488 → ×49. `cp_snap`-путь (173 МиБ) этого не покрывает и требует CP.
- Restore: copy назад (после `ws_save`, либо через `ws_copy`), `set_slot_prev_m(old)`, вернуть `stepc_`; затем replay принятого префикса `a+1` строк тем же prefill (без head), с исходного `pos`. Полный accept (a=k) → rollback не нужен. Снимок/restore — только текущего слота; при PP каждый stage снимает свои слои.

### 3.3 KV write / позиции / room — ~30–50 строк
- Отдельного KV-кода не надо: prefill уже пишет K/V всех n строк в позиции `pos..pos+n−1` (и `ik_tail`). После частичного accept хвост `[pos+a+1,pos+m)` не читается (hist усечён), следующий prefill его перезапишет; при KV-стриминге/архиве добавить `kv_inval` на этот диапазон.
- `IDX_TAIL=128` (`flash.h:141`) → 256: wide пишет 128 сырых ключей + 4 на pooling (было 4+MAXP). Проверить `q.cap`: `room_or_pause(slot, hist+n+1)`/`ensure_region` до раунда; `pos+n ≤ max_ctx_` уже CHECK'нут в `prefill_batch` (:11765); при нехватке места ширину урезать. `pfbn_` по умолчанию ≥PFM (512 QFN / 2048 Q35, `flash.h:155-157`) — 128 < pfbn_, но при `pf_big_off()`/малом `FLASH_PFB` проверить. `prefill_multi` при PP не годится.
- Ширина в PFM-чанк: 128 < PFM у обоих билдов → один chunk, `batch_sel`/`cposh_` работает; графовый ключ включает n (:11818-11827) → для 128 будет свой prefill-граф (нормально, не блокер). `sel_on_`/`pfdec_` берутся от `pos`; при `pos ≥ pfsel_max()` идёт per-row QSA (`k_qsa_dec`), иначе row-group `k_qsa_pfsel` — оба уже ходят на 512-строчных промптах.

### 3.4 capi / server / PP — ~190–320 строк
- Новый `qe_wide_step` (или ветка `qe_spec_step`): гейт `temperature==0`, `!penalties`, `!con`, один слот, c=1; `pos=hist−1`, n=1+k; снимок; `W[r]->wide_verify`; host accept-scan (как `k_accept`, `flash_kernels.cuh:7124`); при a<k — restore + replay a+1; обновить `q.hist`/`q.pending`/`prev_m_=0`; вернуть `cnt=a+1` токенов. Сейчас accept идёт на устройстве, hist — в `spec_step_impl` (`flash_capi.cpp:7817-7827`).
- PP: `FLASH_PAR=pp` идёт через `PpEngine::prefill` (`flash_pp.cpp:294`), `prefill_batch` per stage (:387, :760, :2192) — wide-ветка должна пройти эти же вызовы и снять state на каждом stage. Без PP-ветки паритет-армы (они на `FLASH_PAR=pp`) не проверить. Server (`server/engine.py`) — выбор wide-раунда, вызов нового API, gate и fallback на старый шаг.
- Черновики: наш lookup сам упирается в MAXM: `svt_` (`flash_seq.cu:313`), `kLkWords=1+64` (`flash.h:2483`), матч-сканы `s<64`/`run<64` (`flash_batch.cuh:391,420,459`), lookup-блок `em_` на 32 слова (`flash.h:1048-1049`). Для 127 драфтов нужен отдельный широкий буфер/сканер (или S1-часть) — ~50–100 строк; для прототипа черновики можно подать из тестовой цепочки.

## 4. Что обходится, а что остаётся

**Обходится (не трогаем):** лестница `NT_LAUNCH` (9 call sites / 6 семейств), `k_moe_gu_g` NT=4/32 строки, smem `k_hcd_x<16>`/`k_hcu<16>`/`k_hcd<16>`/`k_moe_dn_g`/`k_jobs`/`k_jobs_p`, `MAXM=64`/`kMaxStepOut`/17 литералов `i*64`/ABI, граф-кэш 129 форм, `ev_max`, маски. Decode-путь и его паритет не меняются.
**Остаётся:** `kMaxBatchRows=64` в `head`/`gemv_w8`/`h4r`/`k_argmax_conf_final` → head кусками ≤64; `logits_` 64 строки (иначе +63.6 МБ до 127 МБ); `IDX_TAIL` 128→256; 64-битная `nf_pending_`/`take_nf`; `pfbn_`/`max_ctx_`/`q.cap` room; `prefill_multi` при PP; pending-снимок 714 МиБ; draft-side буферы (`svt_`, `lk_`, `bdr_`, `em_`, match cap 64); prefill-семейство ≠ decode-семейству по арифметике → отдельный gate (0-diff на copy-edit, 4/4), и при m≤64 `pf_`-ветки `mr>MAXM` уходят в decode-ядра (ширину 16–64 нельзя считать «prefill» без отдельного флага).

## 5. Минимальный прототип и первый эксперимент

**E-W0 (0.5 дня, без нового кода; делать первым).** Тот же арм (`FLASH_PAR=pp`, `FLASH_PP_LAYERS=23,17`, c=1, 1 слот): `FLASH_PFT_HOST=1` уже печатает `[pft] tick/prep/launch/sync` на каждый `prefill_batch` (:11873); после префикса ~2048 прогнать продолжение на n=16/32/64/96/128 (5 повторов, тем же `prefill_batch`, что будет у wide-round), собрать `t(n)` и фит `t=c0+c1·n`; отдельно замерить D2D-копию `state_sizes_of(pend=true)` и один `state_pieces_of`-снимок. Гейт: `t(128) ≤ 25 мс`, `t(128)/t(32) ≤ 1.8`; серо 25–40; убито >45.
**Дешёвый parity-зонд в E-W0:** сравнить argmax последней строки prefill(L) с argmax после prefill(L−1) + один decode-шаг (`forward`) на той же позиции. Если расходятся — prefill-семейство уже не равно decode-greedy, и wide-путь текст-паритет не даст (тогда это отдельный вопрос, до кода).
**P-W1 (1–1.5 дня).** single-worker, без PP: `wide_verify` через `prefill_batch(n=128)` + all-row final `hc_read` + 2×`head(64)` + accept-scan; снимок `state_pieces_of(true)` D2D, restore + replay a+1; gate greedy/temp 0/no penalty; тестовая цепочка-черновик. Гейт: 4/4 text-parity на copy-edit против 32-строчного эталона + tok/s; затем P-W2 PP (`PpEngine::prefill`) и lookup-драфты до 127.
**Решающий замер:** c=1, edit/repeat, `LMAX=127`: ждать ≥2000 tok/s (LEVER §7: 24.7 мс/раунд → 2670; 33 строки → 2010) против 1030 сейчас.

## 6. Стоит ли вместо MAXM=128

- MAXM=128: 11 файлов, ≈400–700 строк, 48 инстансов `NT_LAUNCH`, 5 smem-конверсий, 129 форм графов, +30–45 МБ; и это только ширина — паритет 47–63 сейчас 0/4 (45 не доказан; WIDTH-RETEST-FINAL ещё не прогнан), без N1 128 строк дадут 0/8. Цена по LEVER §7: +12 % (57.1 мс/раунд → 1156 tok/s), а не 2.6×.
- Prefill-wide: ≈300–450 строк на прототип (≈450–700 с PP, server и lookup-драфтами), новый параллельный путь, decode не трогает, ожидание +95–160 % (2010–2670 tok/s) на c=1 copy-edit; но только c=1 (одна непрерывная цепочка; 6 слотов — это `prefill_multi`, отдельная работа) и только после зелёного t(128) и parity-gate. Вопрос 45 строк/паритета он не решает — это другой вопрос (N1).
- **Вердикт:** да, это более дешёвый путь к T≈128 — **если** E-W0 проходит гейт. До него MAXM=128 не поднимать; при провале E-W0 (>45 мс) закрыть 128 как research и остаться на P1 → N1. Сейчас 0.0201 как evidence недостаточно; заказ на E-W0.
