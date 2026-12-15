# WIDTH-RETEST-FINAL — исполняемый план re-measurement 45-строчного вопроса

2026-12-14 · `/home/aleksei/Projects/homelab/ai/qengine` @ `ccc820d` · NEW-образ `qengine:w64-w128` (HEAD + `k_moe_gu_g` NT 4→8 + `CHECK(m≤64)`).
Входы: `docs/WIDTH-DECISION-MATRIX.md`, `docs/FORENSIC-WIDTH-RETEST-PLAN.md`. Один арм = один boot; имена новых армов с `r_`, чтобы не перезаписать старые `d_*/e_*/f_*`.
`f_off` — не эталон f; эталон f — новый `r_f31` (B-гейт к старому `f_w31`). z_* из `/tmp/zretest.sh` для вердикта не годятся (нет `FLASH_LK_STATS_EVERY=1`, f сравнивается с `f_off`). `r_f31` добавлен вторым (в списке задачи его не было): без 8req B-гейта `r_f63` не с чем сравнивать.

## 1. Env / args (копия старых скриптов)

```bash
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
ARGS='--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0'
```

Каждый арм: `${B[@]} ${L[@]} --env FLASH_LK_STATS_EVERY=1 --env FLASH_BLK_LMAX=N`; иных `FLASH_*` не задавать.
`4req` = `--scenarios edit,repeat --max-tokens 300`; `8req` = `--scenarios edit,edit2,repeat,fresh --max-tokens 400`.
Все: `--temperature 0 --conc 1 --reqs 2`; `--conc 1` обязателен (при nrun=4 `lkb::cap` даёт 14 строк). N = `FLASH_BLK_LMAX`+1 = фактические строки.

## 2. Армы в порядке запуска

| # | арм | N | LMAX | доп. env | формат | parity (эталон → ожидание) | роль |
|---|---|---|---|---|---|---|---|
| 1 | `r_w31` | 32 | 31 | — | 4req | `d_w31` → 4/4 | B-гейт; новый эталон 4req |
| 2 | `r_f31` | 32 | 31 | — | 8req | `f_w31` → 8/8 | B-гейт; эталон f вместо `f_off` |
| 3 | `r_e48` | 49 | 48 | — | 4req | `r_w31` → 4/4 | главный старый провал 0/4 |
| 4 | `r_e46` | 47 | 46 | — | 4req | `r_w31` → 4/4 | старый 2/4 |
| 5 | `r_e47` | 48 | 47 | — | 4req | `r_w31` → 4/4 | старый 0/4; локализует границу |
| 6 | `r_w40` | 41 | 40 | — | 4req | `r_w31` → 4/4 | контроль 41 (был 4/4) |
| 7 | `r_w44` | 45 | 44 | — | 4req | `r_w31` → 4/4 | контроль 45; обязателен H[45] |
| 8 | `r_f63` | 64 | 63 | — | 8req | `r_f31` → 8/8 | старый `f_w61` 0/8; LMAX=63 = 64 строки |
| 9 | `r_e48_g33` | 49 | 48 | `QE_DEC_GEMM=33` | 4req | `r_w31` → 4/4 | контроль старого дефолта (6529888) |
| 10 | `r_binv31` | 32 | 31 | `FLASH_BATCH_INVARIANT=1` | 4req | `r_w31` → 4/4 | BINV-эталон; только при остатке |
| 11 | `r_binv49` | 49 | 48 | `FLASH_BATCH_INVARIANT=1` | 4req | `r_binv31` → 4/4 | BINV на остатке 49; только при остатке |

Пункты 10–11 — только если после 3–9 есть остаточная грязь (не pass). При остатке на 64 вместо 49 — `r_binv64`: LMAX=63 (N=64), сравнение `r_binv31` → 4/4; при остатке на 47/48 — та же пара на этой ширине (`r_binvN`, LMAX=N−1).
**Pass criterion:** 4req-арм PASS ⇔ `parity.py` даёт `4 identical, 0 different of 4` и exit 0; `r_f63` PASS ⇔ `8 identical, 0 different of 8`, exit 0. Для вердикта по ширине N≥33 дополнительно E: `H[N] > 0` (см. §4); без E — inconclusive.
B-гейт: `r_w31` 4/4 к `d_w31` и `r_f31` 8/8 к `f_w31`; иначе B=0 → стоп. `r_binv31` обязан 4/4 к `r_w31`, иначе BINV-вывод негоден.
Условные доборы (не более 2, суммарно ≤14 загрузок/≈15 мин): `r_w45` (LMAX=45 → 46 строк, 4req, vs `r_w31`), повтор pivotal-арма, BINV другой ширины.

## 3. Вызов ab.py и parity.py

Точный вызов `ab.py` — `run()` в §7 (там же полный env). `--out` = `/home/aleksei/Projects/homelab/ai/qengine/bench/w64/results`; `--keep` оставляет `qe-w64-$nm` для съёма логов. Parity: аргументы `baseline.json candidate.json`, exit 0 = equal; stdout сохранять в `$OUT/parity-$cand.txt` (в JSON его нет).

```bash
cd /home/aleksei/Projects/homelab/ai/qengine; P=bench/w64/parity.py; R=bench/w64/results
python3 $P $R/d_w31.json $R/r_w31.json      # gate: r_w31: 4 identical, 0 different of 4
python3 $P $R/f_w31.json $R/r_f31.json      # gate: r_f31: 8 identical, 0 different of 8
for a in r_e48 r_e46 r_e47 r_w40 r_w44 r_e48_g33; do python3 $P $R/r_w31.json $R/$a.json; done
python3 $P $R/r_f31.json $R/r_f63.json      # r_f63: 8 identical, 0 different of 8
python3 $P $R/r_w31.json $R/r_binv31.json   # BINV ref; then r_binv31 vs r_binv49/r_binv64
```

First break: строки `DIFF <scenario>/c1/#i ... first at N` (0-based N; `—` если identical). Старые: `e_w46` 367; `e_w47` 366/354; `e_w48` 337/335; `f_w61` 401/406/246. Те же смещения после фикса = дыра не была их причиной.

## 4. E: подтверждение rows/step ≥33 из [lkstats]

- После ab.py и ДО `docker rm`: `docker logs qe-w64-$nm > $OUT/$nm.log 2>&1`; затем `grep -a '^\[lkstats\]' $OUT/$nm.log > $OUT/$nm.lkstats` и `grep -a '^\[stats\] SpecDecoding' $OUT/$nm.log > $OUT/$nm.specstats`. В JSON ab.py только `tail -6` (`bench/w64/ab.py:189`) — этого мало.
- Поля строки: `steps=`, `rows/step=`, `offered=`, `accepted=`, `lookup_share=`, `accept_rate=`, `match_max=`. Только строки со `steps=1`: `m=round(rows/step)`, `H[m]++`; строки `steps>1` в H не идут (только суммы offered/accepted и диагностика).
- E для ширины N: `H[N] > 0` (есть одношаговая строка ровно с N строками; для 45 — H[45]); тогда H[≥33] есть. Нет H[N] → E=0 → inconclusive: один повтор с большим max-tokens/повтором; снова E=0 — стоп. `match_max` кумулятивен, LMAX — потолок, а не факт.
- `accept_rate = Σaccepted/Σoffered` по всем `[lkstats]` (не среднее процентов); `lookup_steps≈Σ(lookup_share*steps)` (в строке только `lookup_share`, отдельного поля нет). Это диагностика, не pass criterion. Из последней строки `[stats] SpecDecoding ... Accepted: A tokens ... S steps` mean acceptance length=`(A+S)/S`; ≥33 ⇒ E_act (был шаг с accepted≥32), усиливает E; отсутствие E_act E не опровергает.
- Identity: JSON `image=="qengine:w64-w128"`, `ready:true`, `env` ровно B+L+`FLASH_LK_STATS_EVERY=1`+LMAX (+ extras), `args` как выше; в `log_head` есть `build w64-w128`; нет CHECK/abort. `ready:false` — брак → B=0.
Парсер H/E — в конце §7: печатает `H=` и `E>=33=`; для каждой ширины N из §2 проверять наличие H[N].

## 5. Решающая таблица (сначала B=1; для вердикта на ширине — E)

| Ситуация | Вердикт |
|---|---|
| B=0: `r_w31` не 4/4 к `d_w31`, `r_f31` не 8/8 к `f_w31`, build не `w64-w128`, `ready:false`/CHECK | `inconclusive`: образ/эталон не сравним; стоп до выяснения, GPU не тратить |
| E=0: нет одношаговой H[N] или H[≥33] | `inconclusive`: тест не дошёл до ширины; один повтор длиннее, снова E=0 — стоп; «45 clean» без H[45] не засчитывать |
| `r_w40` или `r_w44` <4/4 (при E) | `inconclusive`: регрессия/баг фикса/шум, не потолок; один повтор, затем стоп |
| `r_e46`, `r_e47`, `r_e48` =4/4; `r_f63`=8/8; `r_w40`,`r_w44`=4/4; `r_e48_g33`=4/4 | «дыра была причиной»; потолка 45 в диапазоне 41–64 нет |
| все старые ширины восстановились (дефолт NEW), но `r_e48_g33`<4/4 | не «дыра»: восстановление дал сдвиг дефолта `QE_DEC_GEMM` (6529888); остаток на g33 — отдельный потолок |
| хоть одна из 47/48/49/64 <pass; `r_w40`,`r_w44`=4/4; BINV на остатке =4/4 | «численный потолок реален» на остаточной ширине; часть восстановилась — дыра объясняет только её |
| та же остаточная грязь, BINV<pass | `inconclusive`: numerics не доказан (второй дефект или BINV неполон); не ceiling; идти в BDUMP/первый слой |
| смешанный: 47 восстановился, 49/64 нет | см. строку «численный потолок реален»: дыра объясняет восстановленную часть, BINV на остатке. Если 45=4/4, а 47 нет — «потолок ≥47 воспроизведён на исправленном коде»; точное 46 (LMAX=45) — условный добор |

Стоп-правило: один проход 1–9; BINV-пара только при остатке; не более 2 условных доборов (`r_w45`, повтор, BINV другой ширины), суммарно ≤14 загрузок/≈15 мин. Если картина не подходит ни под одну строку — `inconclusive`, не добирать флаги/ширины. n≥3 не нужны (детерминизм, BENCH.md §5); при пограничном — один повтор.

## 6. Ожидаемое время

9 обязательных загрузок ≈9.5 мин (60+65+60+60+60+60+60+70+60 с; boot ~40–50 с доминирует); + BINV-пара ≈2 мин ⇒ 11 загрузок ≈11.5–12 мин GPU, с паузами/логами/parity ≈12–13 мин. Без остатка (BINV не нужен) ≈10 мин. Потолок 14 загрузок/≈15 мин.

## 7. Готовый скрипт (запускать после ZWAIT_DONE; порт 18130; /tmp/zwait.sh и /tmp/zretest.sh не трогать)

```bash
#!/bin/bash
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine; OUT=$REPO/bench/w64/results; IMG=qengine:w64-w128; PORT=18130
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
ARGS='--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0'
run() {  # nm scen mt lmax [extra --env ...]
  local nm=$1 scen=$2 mt=$3 lmax=$4; shift 4
  local cdir=/tmp/qe-corpus/$nm
  rm -rf "$cdir"; mkdir -p "$cdir"
  echo "=== $nm $(date +%H:%M:%S)"
  python3 "$REPO/bench/w64/ab.py" --name "$nm" --image "$IMG" --out "$OUT" --corpus "$cdir" --port "$PORT" \
    --temperature 0 --keep --scenarios "$scen" --conc 1 --reqs 2 --max-tokens "$mt" --args "$ARGS" \
    "${B[@]}" "${L[@]}" --env FLASH_LK_STATS_EVERY=1 --env FLASH_BLK_LMAX="$lmax" "$@" 2>&1 | tail -3
  docker logs "qe-w64-$nm" > "$OUT/$nm.log" 2>&1 || true
  grep -a '^\[lkstats\]' "$OUT/$nm.log" > "$OUT/$nm.lkstats" || true
  grep -a '^\[stats\] SpecDecoding' "$OUT/$nm.log" > "$OUT/$nm.specstats" || true
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1 || true
  sleep 2
}
par() {  # base cand
  python3 "$REPO/bench/w64/parity.py" "$OUT/$1.json" "$OUT/$2.json" > "$OUT/parity-$2.txt" 2>&1
  local rc=$?
  printf 'parity %s vs %s: rc=%d, %s\n' "$2" "$1" "$rc" "$(tail -1 "$OUT/parity-$2.txt")"
  return $rc
}
cd "$REPO"
run r_w31 edit,repeat 300 31
par d_w31 r_w31 || { echo B_GATE_FAIL; exit 1; }
run r_f31 edit,edit2,repeat,fresh 400 31
par f_w31 r_f31 || { echo B_GATE_FAIL; exit 1; }
run r_e48 edit,repeat 300 48
run r_e46 edit,repeat 300 46
run r_e47 edit,repeat 300 47
run r_w40 edit,repeat 300 40
run r_w44 edit,repeat 300 44
run r_f63 edit,edit2,repeat,fresh 400 63
run r_e48_g33 edit,repeat 300 48 --env QE_DEC_GEMM=33
fail=""
for spec in r_e48:49 r_e46:47 r_e47:48; do a=${spec%:*}; n=${spec#*:}; par r_w31 "$a" || fail="$fail $n"; done
par r_w31 r_w40 || echo CONTROL_FAIL_r_w40
par r_w31 r_w44 || echo CONTROL_FAIL_r_w44
par r_w31 r_e48_g33 || echo G33_FAIL
par r_f31 r_f63 || fail="$fail 64"
if [ -n "$fail" ]; then
  rn=$(printf '%s\n' $fail | sort -n | tail -1)
  run r_binv31 edit,repeat 300 31 --env FLASH_BATCH_INVARIANT=1
  par r_w31 r_binv31 || { echo BINV_REF_FAIL; exit 1; }
  run "r_binv$rn" edit,repeat 300 $((rn-1)) --env FLASH_BATCH_INVARIANT=1
  par r_binv31 "r_binv$rn" || echo BINV_FAIL_$rn
fi
python3 - "$OUT" <<'PY'
import glob, os, re, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'r_*.lkstats'))):
    h = {}
    for l in open(f, errors='replace'):
        s = re.search(r' steps=(\d+)', l); r = re.search(r' rows/step=([0-9.]+)', l)
        if s and r and int(s.group(1)) == 1:
            m = round(float(r.group(1))); h[m] = h.get(m, 0) + 1
    print(os.path.basename(f), 'H=', sorted(h.items()), 'E>=33=', any(m >= 33 for m in h))
PY
```

Критерий E из вывода: для каждой ширины N из §2 в её `lkstats` есть H[N] (>0); отсутствие → E=0 → inconclusive. `steps>1` в H не входят; `accept_rate` — диагностика.
