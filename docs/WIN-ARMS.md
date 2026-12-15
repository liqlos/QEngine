# Армы для окна: что прогонять и в каком порядке

Всё — env, без пересборки. Один арм = один boot qengine (≈20-40 с загрузка + прогрев).
Сбор метрик всегда: `python3 bench/w64/win_metrics.py --out /tmp/win_<arm>.jsonl --interval 5 --duration <sec> --arm <arm> --log docker:gpu-broker-qengine --summary --json > /tmp/win_<arm>.summary.json`.
Нагрузка: `python3 bench/agentload.py --slots 8 --turns 3 --tasks 60 --seeds 1 ... --url http://127.0.0.1:18080` (или ab.py для c=1/c=4).

## P0 — обязательные проверки (5 минут)

| # | что | команда | PASS |
|---|---|---|---|
| P0.1 | конфиг живой | `bash bench/w64/win_setup_check.sh` | `max_model_len 215040`, `max_num_seqs 6`, `kv_pool 1290240`, 6 слотов в stats, 400 на cap+8 |
| P0.2 | резерв | `DRY_RUN=0 bash bench/w64/fit_max_ctx.sh` | свободно >= 3.0/2.5 ГБ, `host_backed_mb == 0` |
| P0.3 | AL и скорость | `bash bench/w64/kf4_accept.sh` (KF4 vs INT6, n=3) | KF4 не хуже по AL и tok/s, parity 100 % |

## P1 — сравнение раскладок (по 10 мин)

| # | арм | env | что доказывает |
|---|---|---|---|
| A1 | KF4 6 x 215040 (жёстко) | `FLASH_MAX_SEQS=6 FLASH_SLOT_CAP_PCT=100 FLASH_KV_POOL_TOKENS=1290240 --max-ctx 1024K` | целевая конфигурация: goodput, fill, TTFT |
| A2 | KF4 6 x 215040 (динамика) | `FLASH_SLOT_CAP_PCT=0` | цена жёсткости: не режет ли динамика хвост |
| A3 | ~~INT6 8 x 107520~~ **снят**: чекпойнт INT6 удалён 2026-12-15 (нужен re-download) | — | — |
| A4 | KF4 4 x 262144 | `FLASH_MAX_SEQS=4` | «большие окна против количества» |
| A5 | KF4 + margin 256,2560 | `FLASH_EC_MARGIN_MB="256,2560"` | цена резерва в tok/s |
| A6 | KF4 + BLK_LMAX 31 | `FLASH_BLK_LMAX=31` | ширина на 6 слотах (m=18 -> 19?) |

## P2 — ретест 45 строк (11 boot, ~12 мин)

`bash` по `docs/WIDTH-RETEST-FINAL.md`, образ **`qengine:w64-w128`** (NT=8), `FLASH_LK_STATS_EVERY=1`.
PASS: `parity.py <ref> <cand>` -> `4 identical, 0 different of 4` на 47/48/49 и `8/8` на 64, при подтверждённых `rows/step >= 33`.

## P3 — необязательное

| # | что | зачем |
|---|---|---|
| B1 | `FLASH_PP_LOOKUP=0` на 6 слотах | риск m=36 при lookup (CHECK) — проверить, не падает ли |
| B2 | 10 слотов (`FLASH_MAX_SEQS=10`) | потолок строк m=30; окно 104857 |
| B3 | 16 слотов (`FLASH_MAX_SEQS=16`) | m=48 -> CHECK падает; с `FLASH_BATCH_K1_N=4` m=32 — проверить |

## Правила окна

1. Перед каждым армом — `gpu_status`/`win_metrics --summary`: чужих джобов нет.
2. Между армами `docker rm -f` не нужен, но `win_metrics` всегда закрывает JSONL (иначе окно теряется).
3. Любой FAIL по P0 — стоп, чинить конфиг, а не мерить дальше.
4. Всё, что попадает в docs, — только с именем арма и CI.
