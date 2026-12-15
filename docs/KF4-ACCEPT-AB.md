# KF4-ACCEPT-AB — приёмка KF4 против INT6: acceptance length, скорость, паритет, goodput

**2026-12-15: чекпойнт INT6 удалён с диска по указанию владельца** (освобождено 51 ГБ). Для A/B KF4 против INT6 его нужно скачать заново: `hf download bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine --local-dir models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212`. До этого `kf4_accept.sh` в режиме INT6 не запустится (preflight откажет), и арм A3 в WIN-ARMS снят.

2026-12-14, дерево `/home/aleksei/Projects/homelab/ai/qengine`. Прогон: `bench/w64/kf4_accept.sh`; сбор метрик и таблица:
`bench/w64/kf4_accept.py`. Замер 07:21–08:03 (W64 §17, §21) дал tok/s, память и паритет, но **не дал
acceptance length** — владелец спросил, не снижает ли 4-бит принятие драфтов. Эта кампания отвечает
числом и заодно закрывает качество на агентской нагрузке.

## 1. Что измеряется

Один прогон = один чекпойнт: `edit,repeat` × `c=1,4` × 2 запроса, 300 токенов, T=0, PP 23/17, `--mtp-k 2`,
lookup on, `--keep` (stats и лог снимаются до `docker rm`). N=3 на арм, порядок перемешан (`ORDER_SEED`),
сиды одни и те же.

| величина | откуда | зачем |
|---|---|---|
| **AL**, acceptance length | `[stats] SpecDecoding metrics`, только окно измеренных запросов | (accepted + steps) / steps = токенов на верифицирующий шаг; прогрев в окно не входит |
| accepted / drafted | те же строки, отдельно MTP и lookup | видно, что именно просело: голова драфтера или lookup |
| tokens_per_step | `/api/stats` `rate.tokens_per_step` = session `gen_tokens` / `seq_steps` | независимая сверка AL; расхождение >5 % значит окно лога не совпало |
| tok/s c=1 и c=4 | `agg_tok_s` из `ab.py` | скорость, ради которой затевается переключение |
| parity | `parity.py` против INT6-референса, по каждому запросу | качество greedy-ответов; KF4 обязан повторить все 24 |
| tasks/h, solved, check pass | `agentload.py` при `TASKS>0` | качество на агентской нагрузке — единственное, что реально проверяет 4-бит |
| per-job tps | `/api/stats` `jobs[].tps` | разложение скорости по задачам |

Рядом с JSON прогона ложатся `*.spec.json` (AL, accepted/drafted, MTP/lookup), `*.stats.json`
(/api/stats: rate, session, jobs), `*.parity.json`, `*.agentload.json`; манифест кампании —
`kfa_manifest.json` (образ, env, порядок, порты, чекпойнты).

## 2. Как читается

`python3 bench/w64/kf4_accept.py --verbose` печатает таблицу arm | n | tok/s c1 | tok/s c4 | AL |
accepted/drafted | tokens/step | parity | tasks/h, затем по каждой метрике: mean ± stdev, 95 % CI,
разницу с Welch t и bootstrap CI, парную разницу (rep i против rep i) и вердикт.

Правила вердикта — как в `bench/w64/stats.py`: **DIFFERENT** только если bootstrap 95 % CI разницы не
содержит 0 **и** Welch p < 0.05; **NO DIFFERENCE**, если CI содержит 0; **BORDERLINE**, если CI нуль
исключает, а p ≥ 0.05 («не называть»); **REFUSED** при n < 2. Парная разница печатается отдельно —
она сильнее по дизайну, но вердикт выносится по непарной, как в проекте.

Сверки: `aligned` (лог покрыл ровно окно измеренных запросов), `tokens_match_pct` (сумма токенов окна
против JSON прогона), `cross_ok` (AL против tokens_per_step). Если `aligned=false` — число не годится.

## 3. Что заблокирует переключение на KF4

1. **AL DIFFERENT и ниже** (CI исключает 0, Welch p < 0.05) — 4-бит ухудшил принятие драфтов;
   выигрыш speculation падает, и c=4 просядет следом.
2. **parity < 100 %** — любой разошедшийся ответ на greedy `edit/repeat` при T=0. Шесть ответов
   (W64 §17.3: 4/4) доказательством не были; теперь 24 и KF4 обязан их повторить.
3. **goodput DIFFERENT и ниже** либо check pass / success rate ниже на >2 pp.
4. **tok/s c=1 или c=4 DIFFERENT и ниже** — скорость и есть смысл переключения.
5. **preflight** (прогон не стартует): индекс чекпойнта ссылается на отсутствующий файл (сейчас у KF4
   не доехал `ngram_int8.safetensors`), нет `model.safetensors.index.json`, шарды не непрерывны, файл
   моложе `FRESH_S`, чужой `qe-w64-*` контейнер, занятый порт, нет образа; обход — `ALLOW_INCOMPLETE=1`, но такая кампания несравнима с чистой.

Статусы сводки: **OK** — регрессий нет, паритет полный, goodput измерен; **OPEN** — регрессий нет, но
goodput не измерен или критическая метрика BORDERLINE (не аргумент ни за, ни против); **BLOCKED** —
сработал пункт 1–5; **INCOMPLETE** — нет AL/parity/stats sidecar.

## 4. Запуск и артефакты

```
bash bench/w64/kf4_accept.sh                    # 2 x 3 прогона
TASKS=80 bash bench/w64/kf4_accept.sh           # + goodput и solved/check pass по армам
IMG=qengine:w64-r21 PREFIX=kfa2_ bash bench/w64/kf4_accept.sh
python3 bench/w64/kf4_accept.py --dir bench/w64/results --prefix kfa_ --verbose
```

Результаты: `bench/w64/results/kfa_<rep>_<arm>*.json`, сводка `/tmp/kfa/summary.json`, rc 0 (OK/OPEN),
1 (BLOCKED), 3 (INCOMPLETE). Скрипт ничего не собирает и не рестартует: окно эксперимента — один прогон
на машине, чужой `qe-w64-*` контейнер останавливает кампанию.
