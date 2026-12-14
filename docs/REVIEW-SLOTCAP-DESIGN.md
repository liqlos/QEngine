# REVIEW-SLOTCAP-DESIGN — жёсткий per-slot cap контекста (Qwen3.8-27B, src/engine.cpp)

## Вердикт

- `max_ctx_` — правильный шов для жёсткого потолка ОДНОЙ последовательности. Но сначала сверить движок и имя: `FLASH_*` в этом дереве принадлежит Flash-Next (`model_profile.ENV_OWNERS`: `("FLASH_", QFN)`, строка 427; `docs/README.md:37` уже упоминает `FLASH_SLOT_CAP_PCT=100` для пула 860160/8). Для 27B (`libqengine.so`, `src/engine.cpp`) имя должно быть `QE_SLOT_CAP_PCT`.
- Если владелец имел в виду Flash-Next, шов другой: `FE::ctx` (`flash_capi.cpp:6101`, getter 6373), а не `engine.cpp:1019`; это отдельный review. Ниже — 27B.
- Flash-Next (если цель он): шов — `FE::ctx` рядом с уже существующим клампом `if (pool < e->ctx) e->ctx = pool` (`flash_capi.cpp:6101-6108`): `e->ctx = min(e->ctx, (int)(pool / num_slots * pct / 100))`, где `pool = e->np * e->period`, `num_slots = e->sl.size()` (`qe_num_slots` 9558). `e->ctx` — тот же `qe_max_context` (6373) и `QE_START_TOO_LONG` (6646); он участвует в плане памяти (`need(e->ctx)`, `size_ctx`, `cp_ctx`), поэтому кап — только ПОСЛЕ плана. Там настоящие dynamic slots (`FLASH_DYN_SLOTS`): доля — стартовый pool/nslots, не закреплённый раздел.
- Патч верен по сути: после строки 1020, до warning про DFlash2 и печати, `if (pct > 0) max_ctx_ = min(max_ctx_, (int)(pool_tokens_ / nslots * pct / 100))` (округлить вниз до 256, как `round_cap`). `min` с уже посчитанным `max_ctx_` сохраняет `main_cap`, `max_pos`, `pool_tokens_ - slack_` и `kv4_cap - 1024`.

## 1. Кто читает max_ctx_ и что заденет

- Это единственный источник per-sequence лимита: `ensure_cap:1257` (`need > max_ctx_` → false), `round_cap`/`min_cap` 1089/1099, `unpause_slot` 1400/1411, `can_admit`/`pause_for` 1778-1837, `capture` 3693, `pick_slot` 3848, `start_begin` need 4160, batch 5179/5343-5380, `pool_shrink` 5577, dyn-grow 5846, `qe_max_context` (capi.cpp:269).
- Через `qe_max_context` кап сам доходит до сервера: `Engine._init` (engine.py:226-232) ставит `max_t`, `max_t_engine`, `slots=[max_t]*n`; далее `limits()` 5416, `too_long` 2731, `run()` 2857, стопы по `slots[slot]` 3899/4073/4110, `max_new` 3705, `/props`.
- `req_ctx_` (engine.cpp:104, 5969) — requested `max_t` в ключе decode-calibration cache. После капа ключ должен включать cap/`max_ctx_` (или `req_ctx_ = max_ctx_`), иначе калибровка переиспользуется между разными cap.
- kv4: `kv4_cap`/staging считаны раньше (985-1018) из полного `want`; кап после 1020 только уменьшит `max_ctx_` — корректно, staging останется больше нужного (лишняя VRAM). Для минимального патча ок; можно потом считать `want` от капа.
- DFlash2: `dfl_init(max_t)` идёт до `plan_slots` (401 vs 410) и решал по requested контексту; если кап ниже `dfl_req_`, сработает warning 1021, drafter останется загружен. Не ломает; если кап существенный — передавать в `dfl_init` уже капнутый кандидат либо принять warning.
- YaRN: фактор и `size_ctx` посчитаны от `cfg_.max_pos` до пула; кап их не пересчитывает. Токены верны, но YaRN и буферы останутся на больший контекст. Не блокер, отметить отдельно.
- Снимки/архивы/graph-кэш: `place()` чистит graphs; снимки и архивы привязаны к позициям, а `max_ctx_` после старта не мутирует (в 27B сжимается только `pool_tokens_`) — «статический» кап получается сам. `qe_slot_info.cap` — текущая capacity региона, не потолок; `pool_info.max_context` = `e.max_t` = кап.

## 2. Запрос выше капа и max_prompt_tokens

- Штатный путь 400: chat 5494 → `gen.too_long(ids)` → 400 `invalid_request_error`, `code: context_length_exceeded`, текст «maximum context length is {cap}»; `/v1/messages` 5724 → 400 «prompt is too long: N tokens > cap maximum». Оба берут `cap = max(self.engine.slots) - mtp_k - 2`.
- `max_prompt_tokens = max(e.slots) - mtp_k - 2` верно РОВНО потому, что `e.max_t = qe_max_context()` уже капнут, а `self.slots=[max_t]*n` строится после (engine.py:226-260). Не считать кап отдельно на сервере — рассинхрон.
- Граница сходится: `pick_slot.fits` требует `n + k + 1 <= max_ctx_`; при `n <= cap - mtp_k - 2` и `k <= mtp_k` это `n + mtp_k + 1 <= cap - 1`.
- Обход без `too_long`: 27B `start_begin` НЕ возвращает TOO_LONG (-3); `pick_slot` даёт -1 → `StartRefused(NO_ROOM)` → 503 `engine_no_room` с retry. Значит 400 существует только благодаря серверному pre-check — тест обязателен.
- Если ответ дорастает до капа: сервер `len(ids)+n+8 >= slots[slot]` (3899, 4073, 4110) → `finish_reason: length`; дефолт `max_new = e.max_t - len(ids) - 16` (3705). Жёсткий край движка — CHECK `context full` (3609/5209/5362); 8-токеновый зазор сервера и не даёт в него влететь — не убирать.
- `max_output_tokens` остаётся None (ответ едет до капа). В `limits()` добавить `slot_cap_pct` и `slot_share_tokens = e.pool_tokens // max(1, len(e.slots))`.

## 3. Семантика, имя, где печатать

- Имя для 27B: `QE_SLOT_CAP_PCT`. `FLASH_SLOT_CAP_PCT` — только Flash-Next. Если один смысл в обоих движках — два раздельных имени, без общего alias (`FLASH_DYN_SLOTS`-алиас в 27B есть, engine.cpp:5701, но profile всё равно пометит FLASH_ как чужой).
- Значение: int, 0 = off; 1..100 = % от равной доли; >100 → clamp 100 с логом; <0/мусор → 0 с warning. База `pool_tokens_ / nslots` (целочисленно), затем `* pct / 100`, вниз до 256. При 0 — ни одного нового вычисления.
- Это верхняя граница, не резерв: n слотов × cap могут не поместиться одновременно (prefix, region slack, slot state; при 100% сумма = pool, а usable = pool − slack). `ensure_cap` по-прежнему арбитр; обещать «гарантированную долю» нельзя, только «не больше доли».
- Минимум: если `cap < mtp_k + 3` (`max_prompt_tokens <= 0`) — отказ на старте внятным сообщением (как `_exit(3)` для малого пула), а не 400 на всё.
- Печать: (1) стартовая строка движка сразу после `KV pool:` (1077), только при pct>0: `slot cap: QE_SLOT_CAP_PCT=75% of equal share (pool/nslots=107520) -> max context 80640`; (2) `context_line` (app.py:655) — причина «by QE_SLOT_CAP_PCT» вместо общего «by the engine»; (3) `limits()`/`/v1/models`/`/props` — `slot_cap_pct`, `slot_share_tokens`; (4) docs/advanced.md + DEFAULTS-AUDIT.
- Абсолютный `QE_SLOT_CAP_TOKENS` предсказуемее для оператора, но владелец просил % равной доли; если делать оба — `min`, pct=0 = off.

## 4. Dynamic slots (QE_DYN_SLOTS / QE_SLOT_LAZY)

- В 27B это только ленивое состояние слота (`lazy_slots_want` 5700), не изменение числа слотов: `seqs_.size()` фиксирован. `back_slot` при первом использовании слота отнимает его state от верха пула (`pool_shrink` → `ceiling_for(nb+1)`), `pool_regrow` возвращает. `pool_tokens_` на 1019 — пул с ОДНИМ замапленным state-блоком; после N слотов он меньше на N−1 state-блоков.
- Следствие: при lazy=1 «100% = pool_tokens/nslots» — от стартового пула, не от текущего; после backing слотов доля уже не равна `pool_tokens_/nslots`. `max_ctx_` при shrink/regrow не пересчитывается (и не должен — иначе кап станет динамическим).
- Решение: принять и задокументировать («кап статический, от стартового пула») либо считать от `ceiling_for(nslots)` (худший случай — все state-блоки) и применять кап после блока lazy (~1035). Рекомендую первое для минимального патча. `nslots` брать финальный (после fallback `seqs_.resize(nslots=n)` ~1038), не из env.
- `QE_DYN_SLOTS=0` кап не выключает; `can_admit`/`admit_pool` по-прежнему учитывают state-блоки. С реальными dynamic slots Flash-Next (`FLASH_DYN_SLOTS`, переиспользование/рост слотов) это не связано — там «слот» надо определять заново.

## 5. «Компакция 90-95% / 75%»

- В движке НЕТ компакции контекста (суммаризации). `Engine::compact()` (1154) — дефрагментация KV-регионов (пакует регионы от 0), вызывается из `try_grow`/`ensure_cap`, без порогов и env. `compact_archive` (Flash-Next, хост-слэбы) — возврат слэбов под host memory pressure (`FLASH_ARCHIVE_COMPACT`, `_MB`=2048/с), тоже не про контекст.
- «90-95%» совпадает с клиентским Claude Code: `CLAUDE_CODE_AUTO_COMPACT_WINDOW = ctx - max(ctx/16, 8192)` (`packaging/windows/payload/launcher/claude-local.ps1:104`) — 93.75% от 262144, 92.4% от 107520. `ctx` там — жёсткая таблица (строки 31-39), НЕ из `/v1/models`. «75%» — вероятно целевое заполнение после сжатия (клиентское) или `kParkFrac=0.75` Flash-Next (парковка ≤3/4 архива, flash_capi.cpp:8947) — к контексту отношения не имеет.
- Значит порог «90-95%» — не настройка движка: движок отдаёт 400 при `len(ids) > max_prompt_tokens` (это триггер компакции клиента), сам не суммаризует. Чтобы кап ускорял компакцию, надо выставить `e.max_t` → `max_model_len`/`max_prompt_tokens` и поправить `ctx` в launcher (иначе клиент останется на старом окне и словит 400). «75%» как engine threshold не существует; env для него не заводить.
- Что реально можно крутить в 27B: `QE_KV_ARCHIVE_GB` (бюджет архива), `QE_PREFIX_GB`, `QE_ARCHIVE_MIN` (2048 — не архивировать короче), `evict_one` — LRU при нехватке места (ensure_cap:1290, prefix_room:1659, pool_shrink:5621); порогов по проценту/времени нет. `FLASH_EC_RECLAIM_S`/`FAST`/`ABOVE`/`AWAY`/`SS`, `FLASH_EVICT_MIN_IDLE_S`, `FLASH_KV_ARCHIVE_GB` — Flash-Next (`flash_capi.cpp:1672-1765`); там «90%» = pressure gate `live*10 < cap*9` (экспертный кэш <90% слотов), тоже не контекст; 75% = `kParkFrac`.
- Если владельцу нужен «мягкий порог» использования контекста — это новая серверная/клиентская логика, не 27B engine. Ближайшее существующее — 400 + клиентский `AUTO_COMPACT_WINDOW`.

## 6. Чек-лист тестов

1. Env: 0/1/75/100/>100/отриц./мусор → кап = floor(pool/n)*pct/100 (вниз до 256), >100→100 с логом, off→0; `qe_max_context == min(старый max_ctx_, кап)`.
2. limits: `/v1/models` max_model_len==cap, max_num_seqs==n, kv_pool_tokens не изменился, max_prompt_tokens==cap−mtp_k−2, max_output_tokens None; `/props` n_ctx==cap; `pool_info()["max_context"]==cap`.
3. too_long: prompt == cap−mtp_k−2 стартует; +1 → chat 400 `context_length_exceeded` с cap в тексте, messages 400 «prompt is too long»; 400 до старта движка; `max_prompt_tokens` равен этой границе.
4. Ответ: prompt у границы и большой max_tokens → finish_reason «length» на `len(ids)+n+8 >= slots[slot]`, процесс жив, без CHECK `context full`.
5. ensure_cap: `need > max_ctx_` → false ДО trim/evict (никого не трогает); can_admit/pause_for клампят used к max_ctx_; 2 длинных seq не превышают cap, но суммарно по-прежнему делят pool (возможен отказ/пауза).
6. Регресс pct=0 и nslots=1: прежние ответы/границы; при pct=100,n=1 кап не выше старого max_ctx_ (min).
7. kv4 (`QE_KV_BITS=4`): старт не падает, `max_ctx_ = min(cap, kv4_cap−1024)`, staging не меняет поведение.
8. DFlash2 auto: cap < dfl_req_ → warning 1021, drafter работает; проверить, что не «MTP вместо DFlash2» без причины.
9. YaRN: `--max-ctx` > native + кап: лимиты капа, буферы/фактор те же; пересчёт — отдельным решением.
10. Dynamic slots: `QE_SLOT_LAZY=1` + кап: после backing всех слотов `pool_tokens_ < pool_tokens0_`, `max_ctx_` не меняется на shrink/regrow; fallback nslots меньше → share от финального n; `QE_DYN_SLOTS=0` кап не отключает.
11. req_ctx_/decode-calibration: разные pct → ключ различается (или ключ содержит max_ctx_) — иначе reuse.
12. Документация: advanced.md (`QE_SLOT_CAP_PCT`), DEFAULTS-AUDIT, пометка «верхняя граница, не резерв; доля от стартового пула; lazy-слоты её не пересчитывают».
