# REVIEW-WIN-TOOLS — приёмка аналитики окна и KF4-кампании

2026-12-14, HEAD `70abd1a` (в задаче был `4346c6d`; четыре файла не изменились — md5 совпал). Проверено на
живой машине: движок `qengine:w64-r21` (**не r20**), 8 слотов (`FLASH_MAX_SEQS=8`), `/api/stats` на
`127.0.0.1:18093`, broker `/v1/metrics` на `8096`; парсеры сверены с исходниками `server/metrics.py`,
`server/engine.py` и с 309 файлами прогонов, где есть `[stats]`-строки (`bench/w64/results/*.json` →
`log_tail`). Во время проверки движок перезапускали и переключили с INT6 на KF4 (`QE_MODEL=...KF4...`),
поэтому «живые» числа ниже — из двух окон: INT6 (16:40) и KF4 (16:47+).
Контейнеры не трогались: только GET-запросы, `--self-test`/`--watch`/`--summary`, копия preflight в /tmp.

## 1. Таблица

| tool | claim | verified | bug found |
|---|---|---|---|
| `win_metrics.py` | парсит `[hoststats] 60s: steps=.. lookup_steps=.. (N%) offered=.. accepted=.. (N%) rows/step=..` | да: реальная строка `steps=0 lookup_steps=0 (0%) offered=0 accepted=0 (0%) rows/step=0.00` + `prep big=+1 queued=0 max_inflight=1 wait_ms=0` → все 8 полей и prep | нет |
| `win_metrics.py` | парсит `[chat] slot N prompt P (cached C, prefill T tok/s) \| gen G @ T tok/s` | да: 200 строк из `results/e3_off_r1_server.log`, `req_tps_p50/p95`, `req_cached_pct` считаются | нет |
| `win_metrics.py` | `tokens/step`, `AL` = `gen_tokens/seq_steps` | да: `server/metrics.py:267` считает ровно так; на живом движке `al_cum` = `rate.tokens_per_step` = 2.29 | нет |
| `win_metrics.py` | `al_win` = d(gen_tokens)/d(seq_steps), шум на 3-5 с | да (формула и предупреждение совпадают с doc) | нет |
| `win_metrics.py` | per-slot tps из `jobs[].tps_now`, `jobs[].slot` | да: `slot=job.slot` при `prefill_done` (`server/metrics.py:88`), `tps_now` = скорость за последние ≤10 с (`:242`); слоты = порядок списка (`server/engine.py:816`) | нет |
| `win_metrics.py` | `ctx` = sum(`slots[].pos`) vs `pool_tokens`, `cap sum` | да (live: `ctx 433k/1.05M`, `cap 442k`) | нет |
| `win_metrics.py` | свежий движок: `tokens_per_step=0` | — | **да**: 0 попадал в `al` и давал `BAD SETUP: acceptance_length 0.00`; сегодня движок перезапускали дважды (16:41, 16:42) — окно через рестарт ломается |
| `win_metrics.py` | `--log` добавляет `rows/step`, accepted %, lookup %, prep wait, `[chat]` tps | поля пишутся в JSONL | нет печати в `--summary`/`--report` (обещание docs сильнее кода) |
| `vram_reserve_probe.py` | читает `nvidia-smi` по тому же номеру, что движок (CUDA-ординал) | на этой машине совпадает: `parallel.vram` card0 3699 MB vs smi 3693, card1 3556 vs 3551 (2x3090, `CUDA_VISIBLE_DEVICES=0,1`) | латентно: сопоставления по UUID нет, при другом порядке карт номер разъедется |
| `vram_reserve_probe.py` | вердикт = SETUP-VRAM-RESERVE §6.3: `evicted==0` **и** `free_min >= цель` | нет: цель в вердикте не участвовала | **да**: при `--target 5.0` строка «МАЛО, нужно +1421 МБ», а итог `PASS` |
| `vram_reserve_probe.py` | hog реально занял N ГБ | проверки не было | **да**: при OOM hog не встаёт, а фаза печатает `PASS, вытеснено 0` — ложный PASS ровно на опасных размерах |
| `kf4_accept.sh` | preflight: индекс, свежесть, шарды, образ, порт, чужой контейнер | да на реальных каталогах (индекс 2372 записи, 0 missing; 40 шардов 0..39; `base`+`config` есть; возраст 1213 с и 147954 с > `FRESH_S=120`); синтетика: missing-файл в индексе → FAIL, нет `*.index.json` → FAIL, свежий файл → FAIL, `ALLOW_INCOMPLETE=1` → override rc 0 | нет |
| `kf4_accept.sh`/`.py` | `--collect` снимает `/api/stats` прогона | нет: `ab.py` публикует только `-p PORT:8080`, а `/api/stats` живёт на 9393 (`README.md:132`); `18090/api/stats` → `404 {"detail":"Not Found"}` | **да**: каждый `*.stats.json` = `no /api/stats`, `tokens/step` REFUSED → кампания всегда `INCOMPLETE` |
| `kf4_accept.py` | парсит `[stats] SpecDecoding metrics` | да на 309 логах: `al`, `accepted`, `drafted`, `rate`, `MTP a/d`, `lookup a/d`, `N steps`; `al_pooled=(accepted+steps)/steps` совпал с «Mean acceptance length» (18.14 = (377+22)/22) | нет |
| `kf4_accept.py` | `tokens_match_pct` = токены окна против JSON прогона | — | **да**: `gen` брался из строки `prompt eval time` (это prompt-токены: 1762 вместо 400) → 587-1000 % |
| `kf4_accept.py` | `aligned=false` — «число не годится» | нет: `al_pooled` уходил в AL-сравнение | **да**: невыровненное окно попадало в вердикт |
| `kf4_accept.py` | parity «KF4 обязан повторить все 24» | считалось только по общим ключам | **да**: прогон без одного ответа (7/8) давал 100 %; прогон без `.parity.json` вообще не влиял |
| `kf4_accept.py` | 0 lookup steps | да: `lookup 0/0` → `lk_rate_pct: null`; строка без чанка `lookup` парсится; `0 steps` → `al_pooled: null`, прогон выпадает из сравнения (`AL -`), падений нет | нет |

## 2. Что видно на живой машине

* `--self-test`: 59/59 до и после правок. `--watch --duration 20`: 5 сэмплов, `verdict BAD SETUP: psi 33.0%` —
  окно попало на загрузку движка; через 8 минут `psi 0.1%` и `verdict OK` (+ warn `slot_fill s0 97.9%`,
  dynamic slots). Вывод: коллектор запускать после первого декода, а не вместе с контейнером.
* `/api/stats` (live): `rate.tokens_per_step` = `session.gen_tokens/session.seq_steps` = 2.29; `jobs[]` содержит
  `slot`, `tps`, `tps_now`; `history[].t = epoch s`, ключи `dec/pre/active/queued/power`; `parallel.vram[].card`
  обновляется живьём; `engine.slots` — 8 записей `{off,cap,pos,active,used,prio,paused,vram}`; `host.prep` =
  `{big,queued_small,inflight,max_inflight,wait_ms,run_ms}`.
* `kf4_accept.py --collect` на реальном логе прогона (`evs_5_l16`, 8 запросов по 400 токенов): AL 11.9551,
  `gen_tokens 3200/expected 3200 = 100.0 %` (до правки было бы ≈440 % из prompt-токенов),
  `tokens_per_step 2.2894` снят с 18093.
* Статусы (`--dir` синтетика): полный паритет → `switch: OK`, rc 0; нет sidecar паритета → `INCOMPLETE`, rc 3;
  потерян один ответ → `BLOCKED`, rc 1.
* Противоречие с docs/KF4-ACCEPT-AB §3.5: `ngram_int8.safetensors` у KF4 **есть**, индекс полон (0 missing) —
  блокер снят, preflight проходит.

## 3. Исправления (полный diff — `git diff bench/w64/`)

`win_metrics.py` — 0 от сервера не считать измерением:

    -    out["al"] = al_rate if isinstance(al_rate, (int, float)) else (
    -        (delta or {}).get("al") if delta and delta.get("al") is not None else al_cum)
    +    if isinstance(al_rate, (int, float)) and al_rate <= 0:
    +        al_rate = None  # the server answers 0 until the first verify step: that is not AL=0
    +    out["al"] = al_rate if al_rate is not None else (d_al if d_al and d_al > 0 else al_cum)

`kf4_accept.py` — `gen` из строки `eval time`, а не `prompt eval time`; невыровненное окно не идёт в AL;
`missing_in_cand` в паритете + `INCOMPLETE` при отсутствии sidecar; `--stats-url` для коллектора:

    -        if cur is not None and "eval time =" in line:
    +        if cur is not None and "eval time =" in line and "prompt eval time" not in line:
    -        m["al_pooled"] = spec.get("al_pooled")
    +        usable = bool(spec.get("aligned"))  # an unaligned log window is not a measurement
    +        m["al_pooled"] = spec.get("al_pooled") if usable else None
    +    url = a.stats_url or ("http://127.0.0.1:%d" % a.port if a.port else "")

`kf4_accept.sh` — `--stats-url` на bridge-адрес контейнера (`9393`), т.к. `ab.py` публикует только 8080:

    +  IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "qe-w64-$nm")
    +  python3 "$BENCH/kf4_accept.py" --collect ... --stats-url "http://$IP:$METRICS_PORT/api/stats" --ref "${REF}"

`vram_reserve_probe.py` — вердикт по §6.3, проверка что hog встал, rc=1 на FAIL:

    -        ok = ev <= 32.0 and (p["moves_to_host_delta"] or 0) == 0
    +        target_mb = target.get(c, 0.0) * 1024.0  # SETUP-VRAM-RESERVE 6.3
    +        if free_min < target_mb: why.append("free_min %.0f < цели %.0f MB" % (free_min, target_mb))
    +    return 1 if bad else 0  # the PASS/FAIL of 6.3 is machine-checkable

## 4. Готовность и команды

* Готовы к окну: `win_metrics.py` (self-test, watch/summary/report, парсеры), `vram_reserve_probe.py`
  (read-only режим `--stats ... --target`), preflight `kf4_accept.sh`.
* Требуют правки (уже в дереве, перепроверить на первом прогоне): сбор `--stats-url` в `kf4_accept.sh`/`.py`,
  `gen` в спеке, паритет-покрытие. Без них кампания даёт `INCOMPLETE`.

    python3 bench/w64/win_metrics.py --self-test
    python3 bench/w64/win_metrics.py --watch --out /tmp/win.jsonl --interval 5 --duration 900 \
        --log docker:gpu-broker-qengine --arm w64-pp
    python3 bench/w64/win_metrics.py --from /tmp/win.jsonl --summary --tasks 120
    python3 bench/w64/vram_reserve_probe.py --stats http://127.0.0.1:18093/api/stats --target 3.0,2.5
    python3 bench/w64/vram_reserve_probe.py --stats http://127.0.0.1:18093/api/stats --base http://127.0.0.1:18090 \
        --load 8 --hog 1.8,2.5,3.4 --hog-card 0 --target 3.0,2.5 --container gpu-broker-qengine
    bash bench/w64/kf4_accept.sh                 # после фикса; R=3, TASKS=0 → OPEN
    python3 bench/w64/kf4_accept.py --dir bench/w64/results --prefix kfa_ --verbose

## 5. Остаточные риски

1. `vram_reserve_probe`: сопоставление `nvidia-smi index` ↔ CUDA-ординал только по номеру; при 3+ картах,
   `CUDA_VISIBLE_DEVICES` подмножестве или `CUDA_DEVICE_ORDER=PCI_BUS_ID` нужно сверять по UUID.
2. `win_metrics --log`: `rows/step`, accepted/lookup %, prep wait и `[chat]` tps лежат в JSONL, но не печатаются
   в `--summary`/`--report` — либо печатать, либо поправить docs/WIN-METRICS.md.
3. Порог `TH.psi_bad=5` на этой машине ловит `psi some avg10` загрузки движка (33 % на старте) — окно,
   начатое до первого декода, всегда `BAD SETUP`. `TH.experts_gb=0.05` так же ловил штатный 1.03 ГБ
   host-backed экспертов в INT6-конфигурации при `FLASH_EC_MARGIN_MB=256,2560`.
4. `kf4_accept.py --collect` берёт `stats` один раз в конце прогона; `ab.py` (`stats0/stats1`) по-прежнему
   ходит на 8080 и пишет пустой `{}` — правится вне этих четырёх файлов.
5. `docs/WIN-METRICS.md`: `--tasks` описан как «count per run», а код делит на число прогонов (`/ len(runs)`).
