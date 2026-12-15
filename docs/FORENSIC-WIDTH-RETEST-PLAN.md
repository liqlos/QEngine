# FORENSIC-WIDTH-RETEST-PLAN — 45-row question

Только чтение: /home/aleksei/Projects/homelab/ai/qengine, HEAD ccc820d (feat/w64-pp); docker/GPU/git-записи не было. Вопрос: объясняет ли
дыра k_moe_gu_g (docs/REVIEW-PR1.md §B1, NT=4) провалы паритета 45/47/48/49/63 из docs/W64.md §3.

## 1. Армы, baselines, parity

Ширина W64 = метка FLASH_BLK_LMAX+1; 63 — подпись, f_w61 идёт с LMAX=63 → 64 строки (W64 §3 это оговаривает).

| N | файл (bench/w64/results/) | image | LMAX | parity | first break chars (0-based) |
|---|---|---|---|---|---|
| 45 | e_w44.json | qengine:w64-dec33 | 44 | d_w31 → 4/4 | — |
| 47 | e_w46.json | qengine:w64-dec33 | 46 | d_w31 → 2/4 | edit #0,#1: 367; repeat identical |
| 48 | e_w47.json | qengine:w64-dec33 | 47 | d_w31 → 0/4 | edit: 366; repeat: 354 (оба #0,#1) |
| 49 | e_w48.json | qengine:w64-dec33 | 48 | d_w31 → 0/4 | edit: 337; repeat: 335 (оба #0,#1) |
| 63* | f_w61.json | qengine:w64-row64 | 63 | f_off → 0/8 | 401,401,406,406,401,401,246,246 |

* 64 фактические строки. W64:95 пишет «edit clean» для 47 — по parity.py наоборот: DIFF в edit (367), repeat identical.

Baselines: d_w31 (w64-dec33, LMAX=31, lookup on, 4 запроса edit×2,repeat×2) для e_w44..e_w48; f_off (w64-row64,
lookup off, 8 запросов edit,edit2,repeat,fresh ×2) для f_w61. Parity:
python3 bench/w64/parity.py bench/w64/results/d_w31.json bench/w64/results/e_w46.json
(аргументы baseline,candidate; сравнивает groups[].requests[].text по ключу scenario/c1/#i; exit 1 на DIFF).
Пары те же: (d_w31,e_w44) (d_w31,e_w46) (d_w31,e_w47) (d_w31,e_w48) (f_off,f_w61).
Перепроверено parity.py: e_w44 4/4, e_w46 2/4, e_w47 0/4, e_w48 0/4, f_w61 0/8.
Отдельных файлов с сохранённым выводом parity.py нет: читаются JSON и docs/W64.md:95–99 (там же 367; 366/354;
337/335; 401) + docs/REVIEW-REPORT-FINAL.md:50 (401). Остальные оффсеты выше — пересчёт parity.py по этим JSON.

Общий env (ceil2.sh; L — lookup-часть; e_* без FLASH_LK_STATS_EVERY):
B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1)
ARGS='--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0'
# e_*: --image qengine:w64-dec33 --scenarios edit,repeat --conc 1 --reqs 2 --max-tokens 300 --temperature 0 --port 18109 --keep
# f_*: --image qengine:w64-row64 --scenarios edit,edit2,repeat,fresh --conc 1 --reqs 2 --max-tokens 400 --temperature 0 --port 18106 --keep
# f_off — то же без L; d_w31 (dec33.sh) — то же с L + FLASH_LK_STATS_EVERY=8 --env FLASH_BLK_LMAX=31.

49-стр. варианты (все против d_w31, LMAX=48): n_w48_moefx (FLASH_MOE_DN_FX=1) 2/4, repeat 675; n_w48_fx
(FLASH_ATTN_CHUNK=1) 2/4, repeat 335; x_w48_both (оба) 2/4, repeat 335; e_w48_rows9 (FLASH_ROWS_GEMV=9
FLASH_ROWS_GEMM=9) 2/4, repeat 335; h_w48_pfhc (FLASH_HC_DEC_MAX=40) 2/4, edit 337.
e_w48_{now8s,hoist,w4hx1,half64} — 0/4, 337/335.

## 2. Дефект и патч для re-test

src/flash/flash_kernels.cuh:6800: k_moe_gu_g объявляет constexpr int NT = 4; nt=(cnt+7)>>3 до 8, но циклы j<NT
и red[4][NT][32][4] покрывают только слоты 0..31 списка jrow; у shared-expert job cnt==m, поэтому при m>32
слоты 32..m-1 не пишутся в acth, а k_moe_dn_g их читает (REVIEW-PR1 B1). src/flash/flash.cu:8563 и :8602
(HEAD, из 6529888): CHECK(m <= 32, ...) в обеих ветках grouped MoE. NT=8 нет ни в одной ветке
(git log --all -S 'constexpr int NT = 8' пуст) — только отказ; сейчас HEAD на m>32 падает с этим CHECK.

Патч (HEAD ccc820d):
# src/flash/flash_kernels.cuh:6800 (только k_moe_gu_g)
-    constexpr int NT = 4;
+    constexpr int NT = 8;   // red[4][8][32][4] = 16 KiB < 48 KiB; 8*NT = 64 = MAXM
# src/flash/flash.cu:8563, :8602 — в обеих строках заменить m <= 32 на m <= 64
- CHECK(m <= 32, ...);
+ CHECK(m <= 64, ...);
# необязательно: static_assert(8 * NT >= MAXM); CHECK(cnt <= 8 * NT, ...)
# НЕ трогать CHECK(nt <= 4) :8574; не ставить FLASH_MOE_G=0 / FLASH_ROUTE=2 / FLASH_MOE_DN_FX=1 / FLASH_ATTN_CHUNK=1.

Сборка (по BUILD.md; cd /home/aleksei/Projects/homelab/ai/qengine):
docker build -t qengine:w64-moegu8 --build-arg VISION=0 --build-arg CUDA_ARCHS=86 --build-arg REVISION=w64-moegu8 .

## 3. Что значит «план доходит до N строк» (обязательная поправка)

FLASH_BLK_LMAX — потолок, а не факт: m = 1 + min(lmax, match, lkb::cap(64,nrun,kb), room) (src/lk_budget.h:72,82).
При --mtp-k 2 (kb=2, FLASH_MTP_K=2) и nrun=1 (--conc 1): cap=63 → до 64 строк; при nrun=4 cap=13 → 14 строк.
Поэтому --conc 1 обязателен; FLASH_MAX_SEQS=4 — только число слотов сервера. FLASH_BLK_Q=1, FLASH_BLK_HI=12,
FLASH_PP_LAYERS=23,17. Для N=47/49/63: FLASH_BLK_LMAX=46/48/62. Для старого f_w61: LMAX=63 → 64 строки.
Нужен match ≥ LMAX; FLASH_BLK_L0 / FLASH_LK_AIMD / FLASH_LK_EMA / FLASH_LK_COST не задавать (дефолт 0):

| N | FLASH_BLK_LMAX | --mtp-k (FLASH_MTP_K) | slots | --conc | FLASH_PP_LAYERS |
|---|---|---|---|---|---|
| 47 | 46 | 2 (2) | FLASH_MAX_SEQS=4 | 1 | 23,17 |
| 49 | 48 | 2 (2) | FLASH_MAX_SEQS=4 | 1 | 23,17 |
| 63 | 62 | 2 (2) | FLASH_MAX_SEQS=4 | 1 | 23,17 |

lkb::cap(64,1,2)=63 → L=min(LMAX,63)=LMAX → rows=1+LMAX=47/49/63 (FLASH_BLK_Q=1, без округления).
Старые e_* JSON не содержат rows/step: FLASH_LK_STATS_EVERY не задан (дефолт 256) → lkstats=[]. Косвенно:
e_w44 Drafted=298/13 steps → ≈23.9 строки/шаг; e_w46 419/34→13.3, 464/25→19.6, 287/12→24.9. Значит метка 45
(как и 47) — только потолок; m≥33 не подтверждён. f_w61 (EVERY=8): rows/step 18.25/10.62/3.00/3.00/18.25/13.50,
match_max=63. d_w40 (41, 4/4): rows/step 17.25/30.50/22.00, match_max=40 — mean<32, max per-step не сохранён.
Поэтому в re-test: FLASH_LK_STATS=1 FLASH_LK_STATS_EVERY=1 и смотреть '[lkstats] ... rows/step=' и accepted=
(window=1 шаг) ≥32. Без этого «4/4 вернулся» — пустой результат: шаг мог не дойти до строки 32.
Средние не исключают отдельных шагов >32 (их могло не хватить для DIFF на 45); поэтому и нужен per-step лог.
Доп. контроль достижимости: на HEAD без патча те же армы обязаны упасть с CHECK «grouped MoE ... m=%d» (m>32); если нет — m>32 не достигнут.

## 4. Команды re-test (форма; НЕ выполнялись)

IMG=qengine:w64-moegu8; OUT=bench/w64/results; ARGS='--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0'
# B, L — массивы из §1.
run() { python3 bench/w64/ab.py --name "$1" --image "$IMG" --corpus /tmp/qe-corpus/$1 --port 18120 \
  --temperature 0 --keep --scenarios "$2" --conc 1 --reqs 2 --max-tokens "$3" --args "$ARGS" \
  "${B[@]}" "${L[@]}" --env FLASH_LK_STATS_EVERY=1 --env FLASH_BLK_LMAX="$4"; }
run r_e46 edit,repeat 300 46               # 47 rows; parity.py $OUT/d_w31.json $OUT/r_e46.json → 4/4
run r_e48 edit,repeat 300 48               # 49 rows; parity.py $OUT/d_w31.json $OUT/r_e48.json → 4/4
run r_f62 edit,repeat 300 62               # 63 rows; parity.py $OUT/d_w31.json $OUT/r_f62.json → 4/4
run r_f63 edit,edit2,repeat,fresh 400 63   # старый f_w61 (64 строки); parity.py $OUT/f_off.json $OUT/r_f63.json → 8/8
run r_w31 edit,repeat 300 31               # контроль: parity.py $OUT/d_w31.json $OUT/r_w31.json → 4/4
# baseline f_off повторить на новом образе без L; parity.py $OUT/f_off.json $OUT/r_f_off.json → 8/8
# --keep оставляет контейнер; снять логи до удаления: docker logs qe-w64-$name 2>&1 | grep '^\[lkstats\]' > /tmp/$name.lkstats
# затем docker rm -f qe-w64-$name (иначе следующий run не займёт порт 18120)

## 5. Ожидание и опровержение

Если виновата дыра: e_w46 → 4/4 (было 2/4), e_w47 → 4/4 (0/4), e_w48 → 4/4 (0/4), f_w61 → 8/8 (0/8);
e_w44 и d_w40 остаются 4/4; первые DIFF-смещения исчезают (367/337/335/401), а не сдвигаются.
Подтверждение = (а) в lkstats этих армов реально были шаги с rows/step ≥33 до фикса, (б) после NT=8 + CHECK
m<=64 паритет полностью вернулся. Плюс: при m≤32 новый kernel должен быть прежним (j<nt loops не меняются) →
33/41/45 не портятся. Опровержение: после патча те же строки/те же первые расхождения остаются (47 2/4,
49 0/4, 63 0/8; e_w46 367, e_w48 337/335, f_w61 401/406/246) либо возврат частичный (47 ок, 49/63 нет) → есть
второй механизм. Если rows/step ≤32 во всех шагах — тест не дошёл до дыры (inconclusive), не опровержение.
