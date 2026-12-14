# PREFILL-SCHED: prefill пассами + decode-round после каждого пасса (изменение A)

Дата: 2026-12-14. Область: **только изменение A** из docs/REF-SCHEDULER.md §2.1 (B — парковка/оборот, C —
по-карточный PCIe — не здесь, см. §2.5). Что это: план внедрения с **готовым диффом** к текущему дереву
(флаг FLASH_PF_ROUND=1, по умолчанию всё как сейчас) и A/B bench/w64/e3.sh, который принимает решение.
Дифф проверен: применяется к текущему дереву с patch -p1 --fuzz=0 (сухой прогон), server/app.py компилируется
(py_compile), оба файла движка проходят g++ -std=c++20 -fsyntax-only (полная сборка и ctest — шаг исполнителя, §2.4).

## 0. TL;DR

* **Где decode-round.** На границе **пасса**: prefill-вызов в режиме B возвращается, когда микро-батч (пасс)
  прошёл последнюю стадию (ppb_more -> srv_wait_next), после чего сервер выполняет R полных раундов декода всех
  активных последовательностей; новый пасс не начинается, пока идёт decode-вызов (уже существующий hold в
  srv_decode), поэтому декодер ждёт максимум **один пасс**, а не весь промпт.
* **Чанк = пасс.** Строк за вызов = буфер пасса движка (16384 на медленном линке, FLASH_PFB_BIG), а не 2048,
  как сейчас на busy-пути (FLASH_PPB_MB_BUSY). 30K промпт — 2 пасса вместо 15.
* **R из ITL.** Правило «один пасс — максимум один длинный гэп из двадцати» (5 %) даёт R около 20; guard
  поднимает R, когда измеренный p95 гэпа больше 1.25 x p50, и опускает при запасе 10 %.
* **Дифф:** 4 файла, 279 строк diff, +135 / -6, весь за FLASH_PF_ROUND=1.
* **Риск качества: нет.** Арифметика не меняется ни в одном выражении (те же ядра, тот же PFM-чанк prefill, тот
  же жадный путь, никакой KV-компрессии); меняется только **порядок** работ на GPU. Единственная оговорка —
  пасс не должен выходить за буфер, который движок уже имеет (иначе другой сплит prefill и near-tie могут
  перевернуться, замер 10240 против 8192 в комментарии flash.cu), поэтому дефолт 16384 = текущий буфер, а
  паритет текста — обязательный гейт E3.
* **Решающие числа:** холодный 32K prefill <= 2.5 s (сегодня 4.4-5.5 s на 8 пассах, а на busy-пути режима B до
  ~8 s на 15 пассах); ITL p95 <= 1.25 x off; long-gap share <= 0.05; tasks/hour не ниже разброса повторов off;
  prefill share падает.

## 1. Как выбирается prefill-чанк сегодня

Ссылки на строки — по текущему дереву (server/app.py 6390 строк, src/flash/flash_capi.cpp 10 011,
src/flash/flash_pp.cpp 2208; срез 02:35, файл движка сдвинулся на +7 строк против среза 02:26
(правка bg_take в чужой работе), дифф пересобран против среза 02:35 и применяется с --fuzz=0). Номера строк —
ориентир, дифф контекстный.

### 1.1 Сервер: два пути и доля времени вместо дедлайна

* Admission.__init__ (app.py:1327-1330): pass_bound = multi and engine.prefill_pass_bound().
* app.py:1396-1403: при pass_bound и автоматическом чанке чанк = min(prefill_chunk_idle, PASS_BOUND_CHUNK=4096).
  **В режиме B это не срабатывает**: qe_prefill_pass_bound честно возвращает 0 для e->ppb (flash_capi.cpp:7215),
  поэтому pass_bound=false и чанк остаётся дефолтным 2048.
* join_cap() (app.py:1501-1503): max(chunk, chunk_idle) + 512 — сколько строк промптов вообще может делить батч.
* Цикл (app.py:3166-3220 — prefill-ветка, 3293-3395 — секция декода): budget = prefill_chunk; idle_budget поднимает его до chunk_idle, когда никто не
  декодирует; share = --prefill-share (0.5); если busy и now < decode_until — один decode-шаг, иначе **один**
  prefill-вызов (prefill_multi на несколько промптов или prefill_more на один); после вызова
  decode_until = now + tc * share / (1 - share), где tc — длительность prefill-вызова. Это **доля времени**, а не
  дедлайн: ни ITL, ни очередь в решении не участвуют (REF-SCHEDULER §4.4). Механика «N раундов после чанка» уже
  написана для DSV4 (prefill_turns=slices, dec_left, app.py:3219-3220) — ею и пользуемся.

### 1.2 Движок, TP-путь: пасс есть, но он неполный

qe_prefill_more_slot -> pp_start/pp_run: big = budget > pf_batch_base() - PFM, B = pf_batch_all(...) — это буфер
пасса (на медленном линке FLASH_PFB_BIG = 16384 строк, flash.cu:3198), T = min(budget, B - PFM) — строк за вызов
(flash_capi.cpp:7083-7092). При --prefill-chunk 4096 каждый вызов — один **полный** пасс движка (со всеми
переливками экспертов), но всего на 4096 строк из 16384-строчного буфера: пасс есть, а строк в нём четверть
буфера. Отсюда 8 пассов на 32K.

### 1.3 Движок, режим B (FLASH_PAR=pp): чанк задаёт планировщик микро-батчей, и при busy он 2048

* qe_prefill_multi_caps для e->ppb (flash_capi.cpp:7222-7252) отправляет промпты в очереди стадий и опрашивает
  их; qe_prefill_more_slot -> ppb_more (flash_capi.cpp:4238-4246) — опрос с ожиданием 20 мс, **вызов не привязан
  к границе пасса**.
* ppb_submit (flash_capi.cpp:4085-4109) режет остаток промпта на микро-батчи: pp_microbatch (cost model, минимум
  FLASH_PPB_MB_MIN = 4096), и **if (busy) b = min(b, FLASH_PPB_MB_BUSY = 2048)** — при любом другом декодирующем
  слоте пасс = 2048 строк. Чекпоинты режутся по границам микро-батчей (FLASH_PPB_CK_SNAP).
* Декод: srv_decode (flash_pp.cpp:841-882) поднимает fhold_ на время вызова — новые микро-батчи не стартуют, а
  Unhold после вызова блокирует их ещё на DSHARE/(1-DSHARE) x fwave (по умолчанию 0.5, то есть одно окно пасса).
  Стойло декодера = один микро-батч, но при 2048 строках это ~0.55 s: **15 стоек на 30K промпт** и 15 пассов
  переливки экспертов.

### 1.4 Арифметика пасса: почему X = 16384, а не «мельче»

| конфигурация | стоимость пасса | 32K промпт | источник |
| --- | --- | --- | --- |
| 2 карты, медленный линк (наш стенд) | ~0.55 s **независимо от строк**: каждая карта заново переливает 14-16 ГБ host-backed экспертов | 8 пассов по 4096 = 4.4-5.5 s (TP-путь); 15 пассов по 2048 = ~8-9 s (B, busy) | flash_capi.cpp:4093-4109, flash.cu:3198, REF-SCHEDULER §2.1 |
| 3 карты | 4 x 4096 строк за 1.67 s (0.42 s/пасс) против 7 x 2048 за 2.56 s (0.37 s/пасс) — тот же объём строк | — | flash_capi.cpp:4104 |
| 2 карты, 32K cached | 9 батчей <= 4096 строк за 6.2 s: 0.69 s на 4096-строчный батч | 6.2 s | flash_capi.cpp:4101 |
| после A (2 карты, пасс 16384) | 0.55 s копий + 4 x 0.14 s вычислений на 4096 = ~1.1 s/пасс | 2 пасса = ~2.2 s | оценка из строки выше |

То есть мельче делать нельзя (каждый лишний пасс — ещё 0.55 s переливок и ещё одно стойло), больше буфера —
нельзя без смены сплита prefill. **X = буфер пасса = 16384 строки**, а число пассов на промпт падает в 4-7 раз.

### 1.5 Куда можно вставить decode-round: три точки и выбор

| точка | видит ли сервер границу пасса | кто управляет | проблема |
| --- | --- | --- | --- |
| 1. В движке между микро-батчами (srv_try_post + fhold_/DSHARE) | нет | движок, по времени | гранулярность задаётся окном времени, а не пассом; сервер не может сказать «после пасса — раунд» |
| 2. **Возврат prefill-вызова на границе пасса** (srv_wait_next) + раунды на сервере | **да**, ровно один пасс за вызов | сервер (R по ITL) | вызов блокирует поток планировщика на время пасса (0.55-1.1 s), это уже так для qe_start_finish |
| 3. TP-путь: чанк = пасс, вызов уже граница пасса (budget = B) | да | сервер | меняется только размер чанка |

Выбрана точка **2** (для режима B, на котором идёт стенд) плюс **3** (тот же флаг для TP-пути: budget = пасс).
Плюс новый экспорт qe_prefill_chunk, чтобы сервер брал X из движка, а не из константы 4096.

## 2. Изменение: правило, переменные, дифф

### 2.1 Правило приоритета (код, как он есть в диффе)

Инвариант: **декодер ждёт не больше одного пасса**. Он следует из трёх строк:

~~~python
# server/app.py, цикл: после prefill-вызова — R раундов, и никак не больше одного пасса между ними
if turns and share > 0:              # busy, chunked
    if adm.pf_round:                 # FLASH_PF_ROUND: ровно R раундов каждой активной последовательности
        dec_left = adm.rounds_now()
    else:
        dec_left = max(1, int(getattr(self.args, "slice_passes", 16))) * sum(1 for j in active if not j.finished)
...
if adm.pf_round:
    budget = adm.pass_rows           # один вызов = один пасс строк, не больше

# server/app.py, Admission.rounds_now(): R по измеренному ITL (цель — p95 гэпа <= 1.25 x p50)
if self.gap_p95 > 0 and self.gap_p50 > 0:
    if self.gap_p95 > PF_ITL_X * self.gap_p50:
        self.rounds = min(PF_ROUNDS_MAX, int(self.rounds * 1.25) + 1)
    elif self.gap_p95 < PF_ITL_X * 0.9 * self.gap_p50:
        self.rounds = max(1, int(self.rounds * 0.8))
return self.rounds

# src/flash/flash_capi.cpp, ppb_more(): вызов возвращается по границе пасса
if (pf_round) {
    if (pf.job->done.load(std::memory_order_acquire)) { ppb_finish(e, pf); return 1; }
    e->ppb->srv_wait_next(pass_wait_ms);          // один микро-батч (пасс) через последнюю стадию, <= 4 s
    if (pf.job->done.load(std::memory_order_acquire)) { ppb_finish(e, pf); return 1; }
    return 0;
}
~~~

Почему R около 20, а не 1: пасс стоит ~0.55-1.1 s, и он **не сокращается** меньшим числом строк (копии
доминируют), значит p95 гэпа ограничивается только **долей**: один длинный гэп на R коротких — это R = 20 при
пороге 5 %. Меньше R — p95 гэпа становится равен пассу (и критерий 1.25 x не выполняется), больше — пассов в
секунду меньше; поэтому guard ищет R по замеру, а не верит константе. На стенде ожидаемый R — 20-25.

### 2.2 Переменные (все — только при FLASH_PF_ROUND=1)

| переменная | дефолт | что делает |
| --- | --- | --- |
| FLASH_PF_ROUND | 0 | включает всё изменение (сервер + движок) |
| FLASH_PF_ROUNDS | 20 | стартовое R (дальше его ведёт guard) |
| FLASH_PF_PASS_ROWS | 16384 | строк в пассе (движок режет по своим буферам: srv_cap) |
| FLASH_PF_PASS_WAIT_MS | 4000 | верхняя граница ожидания пасса в prefill-вызове |
| FLASH_PPB_MB_BUSY | (пасс) | при FLASH_PF_ROUND молчание = строки пасса вместо 2048; явное значение сильнее |
| FLASH_PPB_MB_MIN | (пасс) | при FLASH_PF_ROUND планировщик начинает с размера пасса |
| FLASH_PPB_DSHARE | 0 при FLASH_PF_ROUND | окно дека после decode-вызова больше не нужно: ритм задаёт сервер |
| FLASH_PF_ROUNDS_MAX (константа) | 64 | верхняя граница R |

### 2.3 Дифф (применять из корня дерева: patch -p1 < этот блок)

~~~diff
--- a/server/app.py
+++ b/server/app.py
@@ -1327,6 +1327,25 @@
         self.multi = gen.engine.can_prefill_multi() if hasattr(gen.engine, "can_prefill_multi") else False
         # passes bound by the PCIe copies of the host-backed experts (2 cards): the large batch also while requests wait
         self.pass_bound = self.multi and gen.engine.prefill_pass_bound()
+        # FLASH_PF_ROUND=1: a prefill *pass* is the unit of the split, not a token chunk. A pass is the row batch the
+        # engine restages its host-backed experts for (on 2 cards ~0.55 s whatever its rows), so one call is one full
+        # pass of pass_rows rows (the engine's own pass buffer), one round of every decoding sequence follows it, and
+        # the rounds per pass come from the measured inter-token gap (rounds_now). The priority rule is the same first
+        # line: decode first - after a pass no further pass starts until the rounds of every active sequence have run
+        # (the engine starts none while a decode call is in flight, flash_pp.cpp srv_decode's hold).
+        self.pf_round = env_int("FLASH_PF_ROUND", 0) != 0
+        self.gaps = collections.deque(maxlen=512)  # inter-token gaps (s) of the decoding rounds
+        self.gap_p50 = self.gap_p95 = 0.0
+        self.rounds = max(1, env_int("FLASH_PF_ROUNDS", PF_ROUNDS))
+        self.pass_rows = 0
+        if self.pf_round:
+            f = getattr(gen.engine, "prefill_chunk", None)  # the engine: rows of one pass while sequences decode
+            self.pass_rows = max(PFM_ROWS, int(f()) if f is not None else 0)
+            if self.pass_rows <= PFM_ROWS:
+                self.pass_rows = PASS_BOUND_CHUNK  # an engine that does not report its pass (an older build)
+            print(f"[sched] FLASH_PF_ROUND: one prefill pass ({self.pass_rows} rows) per call, then {self.rounds} decode "
+                  f"round(s) of every active sequence; the chunk is the pass (ITL p95 target {PF_ITL_X:.2f} x p50)",
+                  flush=True)
         # shared batches: cut-ins at any time, the longest prompt in flight keeps this share of the rows (0: the old
         # cut-in rounds with the preempt_min gap). Default (None): 0.5 where passes are copy-bound (measured there,
         #), else 0; an explicit value applies on any Flash-Next server
@@ -1361,7 +1380,7 @@
         self.share_min = min(max(0.0, smin), smax)
         self.short = max(1, int(getattr(a, "prefill_short", 4096)))
         self.qa = (self.share_min < smax and getattr(a, "prefill_chunk", 0) > 0 and
-                   getattr(a, "prefill_turns", "time") != "slices")
+                   getattr(a, "prefill_turns", "time") != "slices" and not self.pf_round)  # (pf_round: rounds, not a share)
         # (the cut-in rule between the chunks of a long prompt: engines that prefill one prompt per pass only)
         self.qa_cut = self.qa and not self.multi
         if self.qa:
@@ -1401,6 +1420,10 @@
             a.prefill_chunk = busy
             print(f"[sched] prefill chunk {a.prefill_chunk} also while sequences decode (passes bound by expert copies)",
                   flush=True)
+        if self.pf_round and self.multi and self.pass_rows > 0 and \
+                (getattr(a, "prefill_chunk_auto", False) or a.prefill_chunk < self.pass_rows):
+            a.prefill_chunk = self.pass_rows  # FLASH_PF_ROUND: one call = one pass, so the chunk *is* the pass
+            print(f"[sched] prefill chunk {a.prefill_chunk} = one engine pass (FLASH_PF_ROUND)", flush=True)
         if self.long_share > 0:
             print(f"[sched] cut-ins up to {self.pre_max} tokens join the shared prefill batches at once; the longest prompt "
                   f"keeps {self.long_share:.2f} of the rows", flush=True)
@@ -1500,8 +1523,37 @@
 
     def join_cap(self):  # prompt rows in flight that still share one prefill batch (the idle batch + a tail chunk)
         # (the idle batch only where prompts share batches: gpt-oss's idle chunk is one prompt's call, review pfidle M1)
+        if self.pf_round:  # FLASH_PF_ROUND: the prompts in flight share one pass of rows (the chunk is the pass)
+            return self.pass_rows + 512
         return max(self.g.args.prefill_chunk, self.g.args.prefill_chunk_idle if self.multi else 0) + 512
 
+    def itl_add(self, gap_s):
+        """FLASH_PF_ROUND: one inter-token gap of a decoding sequence - the round it waited for its next token. A decode
+        round is short; the prefill pass between two of them is the one long gap. p50 / p95 of the last 512 are
+        refreshed every 64 gaps: sorted() of <= 512 floats is negligible next to one decode round."""
+        self.gaps.append(gap_s)
+        if len(self.gaps) % 64 == 0:
+            g = sorted(self.gaps)
+            self.gap_p50 = g[len(g) // 2]
+            self.gap_p95 = g[min(len(g) - 1, int(0.95 * len(g)))]
+
+    def rounds_now(self):
+        """FLASH_PF_ROUND: the decode rounds of every active sequence after one prefill pass. One pass may be at most
+        one gap in twenty (5 %) of a sequence's gaps, so the p95 gap stays at the decode step; the count is raised while
+        the measured p95 gap is above PF_ITL_X x its p50 and lowered when it fits with a 10 % margin. The pass itself
+        cannot be made shorter by fewer rows on a copy-bound stand (the expert copies dominate), so the duty cycle is
+        the lever here, not the chunk: fewer rows would only add passes, and one stall each."""
+        if self.gap_p95 > 0 and self.gap_p50 > 0:
+            old = self.rounds
+            if self.gap_p95 > PF_ITL_X * self.gap_p50:
+                self.rounds = min(PF_ROUNDS_MAX, int(self.rounds * 1.25) + 1)
+            elif self.gap_p95 < PF_ITL_X * 0.9 * self.gap_p50:
+                self.rounds = max(1, int(self.rounds * 0.8))
+            if self.rounds != old:  # (E3 reads the last one: the ITL guard's verdict in the log)
+                print(f"[sched] FLASH_PF_ROUND: {self.rounds} decode rounds per pass (gap p95 "
+                      f"{1000 * self.gap_p95:.0f} vs p50 {1000 * self.gap_p50:.0f} ms)", flush=True)
+        return self.rounds
+
     def batch_order(self, now, prefills, budget=None):
         """Prompts in flight in the order they get rows of a shared prefill batch: least left first, aged (as
         pick_next); a long prompt gets what is left of the batch. Prompts that end within one batch (cut-ins) come
@@ -2836,7 +2888,8 @@
         decode_until = 0.0  # while another prompt is prefilled, decode steps run until this time
         # --prefill-turns slices (DSV4's profile default, dsv4_app's policy): after a prompt chunk every decoding request
         # gets one slice of --slice-passes passes before the next chunk, instead of the --prefill-share time split
-        turns = getattr(self.args, "prefill_turns", "time") == "slices"
+        turns = (getattr(self.args, "prefill_turns", "time") == "slices"
+                 or env_int("FLASH_PF_ROUND", 0) != 0)  # FLASH_PF_ROUND: one pass per decode round (DSV4's slices)
         dec_left = 0
         bg_done = True  # idle archiving has nothing left (reset only when a request ends without a decode step; else the idle persist)
         # [ink-ctx-arch] Inkling, [gptoss-rearm] gpt-oss: re-armed after every finished reply too (their archive is host RAM
@@ -3176,12 +3229,15 @@
                 # adaptive chunk: no other slot decoding or waiting -> the larger idle chunk (Flash-Next: its
                 # 4096-row batch); decided per chunk, so a request that arrives meanwhile gets 2048 again
                 budget = self.idle_budget(budget, busy, prefills, adm)
+                if adm.pf_round:
+                    budget = adm.pass_rows  # FLASH_PF_ROUND: one call prefills one pass of rows, no more
                 share = self.args.prefill_share if busy and self.args.prefill_chunk > 0 else 0.0
                 try:
                     finished = []
                     if busy and (dec_left > 0 if turns else time.time() < decode_until):  # the decoders' share
                         dec_left -= 1  # (slices: one engine decode call per loop below)
                     else:
+                        t_pf_gap = None  # FLASH_PF_ROUND: a prefill call feeds no token, so it is not a gap itself
                         tc = time.time()
                         ready = None
                         self.beat("prefill", self.call_limit("prefill"))  # (DSV4: a whole prompt is one call)
@@ -3217,7 +3273,10 @@
                         else:
                             decode_until = time.time() + (tc * share / (1 - share) if 0 < share < 1 else 0)
                         if turns and share > 0:  # (busy, chunked)
-                            dec_left = max(1, int(getattr(self.args, "slice_passes", 16))) * sum(1 for j in active if not j.finished)
+                            if adm.pf_round:  # FLASH_PF_ROUND: exactly the guard's rounds of every active sequence
+                                dec_left = adm.rounds_now()
+                            else:
+                                dec_left = max(1, int(getattr(self.args, "slice_passes", 16))) * sum(1 for j in active if not j.finished)
                     if finished:
                         self.retry_gen += 1  # a prefill ended (in-flight limit, donor done)
                     for cur in finished:
@@ -3293,6 +3352,7 @@
                 active = [j for j in active if not (j.cancelled() and j.check_done())]
                 self.retry_gen += 1
                 bg_done = False
+            t_pf_gap = getattr(active[0], "t_tok", None) if adm.pf_round else None  # FLASH_PF_ROUND: its last token
             t_dec = time.time()
             outbox.batch_begin()
             try:
@@ -3391,6 +3451,8 @@
                 active = []
             finally:
                 outbox.batch_end()
+            if t_pf_gap:  # FLASH_PF_ROUND: the inter-token gap this round gave a decoding sequence (a pass: one long one)
+                adm.itl_add(time.time() - t_pf_gap)
             if adm.qa:
                 qa.add(1, time.time() - t_dec)
             n_active = len(active)
@@ -3437,6 +3499,13 @@
 PAUSE_WAIT = 3.0  # --pause-wait default (s): how long a request that does not fit waits before it pauses others
 LONG_SHARE = 0.5  # --long-share default where passes are copy-bound (the knee for short appends)
 PASS_BOUND_CHUNK = 4096  # the prefill chunk while others decode on pass-bound servers (measured)
+PFM_ROWS = 512  # the engine's prefill row quantum (PFM, flash.cu): every prefill batch is a multiple of it
+PF_ROUNDS = 20  # FLASH_PF_ROUND: decode rounds of every active sequence after every prefill pass. One pass may be one
+# gap in twenty (5 %) of a sequence's inter-token gaps: the p95 gap then stays at the decode step, which is what bounds
+# the stall. A pass is copy-bound (~0.55 s on 2 cards whatever its rows), so fewer rows do not shorten it - every extra
+# pass is one more stall, and the rows of the pass are what buys goodput
+PF_ITL_X = 1.25  # FLASH_PF_ROUND: target of the inter-token-gap p95 over its p50 (the rounds per pass follow it)
+PF_ROUNDS_MAX = 64  # the rounds the ITL guard may raise to (a pass per 64 rounds: 1.6 % of the gaps are stalls)
 
 
 class Job:
--- a/src/flash/flash_capi.cpp
+++ b/src/flash/flash_capi.cpp
@@ -4102,9 +4102,16 @@
     static const double ux = env_double("FLASH_PPB_U_X", 0.65);
     // and at least 4096 rows (the cap allowing): the model misses a per-batch cost that grows with the context (10K after
     // 32K cached, 3 cards: 4 x 4096 rows 1.67 s vs 7 x 2048 2.56 s; a 32K prompt 3.77 vs 3.66 s; FLASH_PPB_MB_MIN)
-    static const int mbmin = env_int("FLASH_PPB_MB_MIN", 4096);
+    // [pf-round] FLASH_PF_ROUND=1: a pass is the unit of the split. It costs the copies of the host-backed experts
+    // whatever its rows (~0.55 s on 2 cards), so the rows of the busy pass are not the lever - the number of passes is:
+    // the planner plans the largest micro-batch its buffers take (FLASH_PF_PASS_ROWS, capped by srv_cap) and the prefill
+    // call returns once that pass is through the pipeline (ppb_more), so one round of every decoding sequence follows
+    // it. FLASH_PPB_MB / FLASH_PPB_MB_BUSY still override the rows both ways.
+    static const bool pf_round = env_int("FLASH_PF_ROUND", 0) != 0;
+    static const int pass_rows = env_int("FLASH_PF_PASS_ROWS", 16384);
+    static const int mbmin = env_int("FLASH_PPB_MB_MIN", pf_round ? pass_rows : 4096);
     int b = env_set("FLASH_PPB_MB") ? env_int("FLASH_PPB_MB", 4096) : pp_microbatch(e->W, e->ppb_bounds, pf.n - pf.i, nullptr, pf.i, ux, mbmin);
-    if (busy) b = std::min(b, env_int("FLASH_PPB_MB_BUSY", 2048));
+    if (busy) b = std::min(b, env_int("FLASH_PPB_MB_BUSY", pf_round ? pass_rows : 2048));
     const int cap = pp.srv_cap(j->base, pf.n);
     b = std::max(PFM, std::min(b, cap - PFM) / PFM * PFM);
     // cuts: the checkpoints, then between two of them as few batches as b allows, of equal rows (multiples of PFM; a
@@ -4239,6 +4246,24 @@
     for (auto& x : e->pfs)
         if (!x.job && x.i < x.n) ppb_submit(e, x);
     if (!pf.job) return pf.i >= pf.n ? 1 : 0;
+    // [pf-round] FLASH_PF_ROUND=1: the call returns at pass granularity - after one micro-batch (one pass) has been
+    // through the last stage - so the server's decode rounds run between two passes and a decoder waits for one pass at
+    // most instead of for a whole prompt. The wait is bounded (FLASH_PF_PASS_WAIT_MS, 4 s: a cold 16K pass on the slow
+    // link; on the timeout the pass goes on and the next call returns it).
+    static const bool pf_round = env_int("FLASH_PF_ROUND", 0) != 0;
+    static const double pass_wait_ms = env_double("FLASH_PF_PASS_WAIT_MS", 4000.0);
+    if (pf_round) {
+        if (pf.job->done.load(std::memory_order_acquire)) {  // (a cancel / a pass completed since the last call)
+            ppb_finish(e, pf);
+            return 1;
+        }
+        e->ppb->srv_wait_next(pass_wait_ms);
+        if (pf.job->done.load(std::memory_order_acquire)) {
+            ppb_finish(e, pf);
+            return 1;
+        }
+        return 0;
+    }
     double wait = block ? 1e12 : (e->pp_idle_polls++ > 0 ? 20.0 : 0.0);
     if (!e->ppb->srv_wait(pf.job.get(), wait)) return 0;
     ppb_finish(e, pf);
@@ -7216,6 +7241,19 @@
     long long mx = 0;
     for (int r = 0; r < e->ng; r++) mx = std::max(mx, e->W[r]->cold_bytes());
     return mx > (8LL << 30) ? 1 : 0;
+}
+
+// [pf-round] the rows of one prefill pass while other sequences decode: the server's chunk under FLASH_PF_ROUND
+// (server/app.py: Admission.pass_rows; one call prefills one pass, then one round of every active sequence). 0: not
+// reported (the server keeps its own --prefill-chunk). Mode B sizes the pass in ppb_submit (the busy micro-batch);
+// else it is the big batch the buffers take (FLASH_PFB_BIG on the slow link, flash.cu) minus one chunk.
+int qe_prefill_chunk(void* p) {
+    FE* e = (FE*)p;
+    static const bool pf_round = env_int("FLASH_PF_ROUND", 0) != 0;
+    if (!pf_round) return 0;
+    const int pass = env_int("FLASH_PF_PASS_ROWS", 16384);
+    if (e->ppb) return std::max(PFM, std::min(pass, env_int("FLASH_PPB_MB_BUSY", pass)));
+    return std::max(PFM, std::min(pass, pf_batch_all(e->W) - PFM));
 }
 
 int qe_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps);
--- a/src/flash/flash_pp.cpp
+++ b/src/flash/flash_pp.cpp
@@ -785,6 +785,7 @@
     std::lock_guard<std::mutex> lk(fmu_);
     if (s == 0) fwave_ms_ = fwave_ms_ > 0 ? 0.7 * fwave_ms_ + 0.3 * (pp_now_ms() - tw0) : pp_now_ms() - tw0;
     fdone_[s] = g + 1;
+    if (last) { fmb_++; fcv_.notify_all(); }  // [pf-round] one micro-batch (one prefill pass) through the pipeline
     if (last && e.final) {
         jb.t_done = pp_now_ms();
         jb.done.store(true);
@@ -810,6 +811,19 @@
     j->cut_g.store(cg, std::memory_order_release);
     j->cancel.store(true, std::memory_order_release);
     return row;
+}
+// [pf-round] wait for one more micro-batch (one prefill pass) through the last stage, at most ms (flash_pp.h)
+bool PpEngine::srv_wait_next(double ms) {
+    const double t_end = pp_now_ms() + std::max(0.0, ms);
+    std::unique_lock<std::mutex> lk(fmu_);
+    const long long n = fmb_ + 1;  // (under the lock: a pass that ends between the calls is not lost)
+    while (fmb_ < n) {
+        for (int s = 0; s < nstage(); s++) srv_try_post(s);  // (a hold / a block window may have ended)
+        const double left = t_end - pp_now_ms();
+        if (left <= 0) break;
+        fcv_.wait_for(lk, std::chrono::microseconds((long long)(std::min(left, 5.0) * 1000)), [&] { return fmb_ >= n; });
+    }
+    return fmb_ >= n;
 }
 bool PpEngine::srv_wait(SrvJob* j, double ms) {
     const double t_end = pp_now_ms() + std::max(0.0, ms);
@@ -867,7 +881,9 @@
             // the decoders' share of the time while prompts are queued (FLASH_PPB_DSHARE, default 0.5 as the server's
             // --prefill-share): after a decode call no micro-batch starts for share / (1 - share) x a micro-batch's
             // time, so the next decode calls run on free stages
-            static const double sh = std::clamp(env_double("FLASH_PPB_DSHARE", 0.5), 0.0, 0.95);
+            // ([pf-round] FLASH_PF_ROUND=1: no time share after a decode call - the server runs its rounds and then
+            // calls prefill for exactly one pass, so a block window here would only idle the stages)
+            static const double sh = std::clamp(env_double("FLASH_PPB_DSHARE", env_int("FLASH_PF_ROUND", 0) ? 0.0 : 0.5), 0.0, 0.95);
             if (--e->fhold_ == 0) {
                 const bool queued = !e->fposted_.empty() && e->fdone_.back() < e->fq0_ + (long long)e->fq_.size();
                 if (queued && sh > 0 && e->fwave_ms_ > 0) {
--- a/src/flash/flash_pp.h
+++ b/src/flash/flash_pp.h
@@ -274,8 +274,14 @@
     int fhold_ = 0;                      // decode steps in progress: no new micro-batch starts (srv_decode)
     double fblock_until_ = 0;            // decoders' share: no micro-batch starts before this time (ms)
     double fwave_ms_ = 0;                // a stage-0 micro-batch's time (moving average)
+    long long fmb_ = 0;                  // [pf-round] micro-batches (one prefill pass each) through the last stage
   public:
     void srv_kick();                     // retry the posts (the decoders' share may have ended)
+    // [pf-round] FLASH_PF_ROUND=1: one prefill pass per server call. srv_wait_next waits until one more micro-batch
+    // (one pass) has been through the last stage, at most ms (true: it did). The server mode B prefill call returns on
+    // it, so the decode rounds that follow a pass see no pass in flight: a decoder waits for one pass at most, never for
+    // a whole prompt.
+    bool srv_wait_next(double ms);
   private:
     void srv_try_post(int s);            // under fmu_
     void srv_run(int s, long long g);
~~~
### 2.4 Как применять и какие гейты

1. patch -p1 < блок выше (он же лежит готовым файлом у исполнителя). Сборка: обычный таргет qflash (CMakeLists.txt:152)
   и образ, на котором гоняется E1 (IMG по умолчанию qengine:w64-hf40 подставь свой).
2. Гейт дерева (PLAN-STATUS §5 п.5): 30/30 ctest + 19/19 python. Дифф не трогает ни одного выражения, но
   qe_prefill_chunk — новый символ, и flash_pp.h меняет класс, поэтому гейт обязателен.
3. Паритет: parity.py на фикстурах ab.py между off и on — это делает E3 (и он же падает с кодом 2, если текст
   разошёлся). Только после этого смотреть на числа.
4. E3 (ниже), один прогон на конфигурацию, arms off/on, R повторов.

### 2.5 Что сюда не входит

Парковка/оборот мест и pause-политика (REF-SCHEDULER §2.2, изменение B), по-карточный линк и D3
(§2.3, изменение C). Они бьют в другую часть хвоста (ожидание места), и мешать их с A в одном A/B нельзя:
выигрыш одного будет списан на другого (§2.4 REF-SCHEDULER).

## 3. Риски

### 3.1 Качество: нет (арифметика не меняется)

В диффе нет ни одного изменения арифметики: те же ядра, тот же PFM-чанк prefill внутри пасса, тот же жадный
путь, та же спекулятивная верификация, никакой KV-компрессии/квантования, ни одного нового вычисления. Меняется
только **порядок и группировка работ на GPU**: сколько строк считается в одном пассе, когда запускается decode-
раунд и когда начинается следующий пасс. Выходные тексты поэтому не меняются — ни один токен не зависит от
расписания, только от входа и KV, которые те же.

Единственная оговорка, которую надо проверить, а не предполагать: если пасс вывести **за пределы буфера**,
который движок уже имеет (FLASH_PF_PASS_ROWS > FLASH_PFB_BIG), меняется раскладка/сплит prefill, а вместе с ним
могут перевернуться near-tie (в дереве это уже измерено для 10240 против 8192: md5 совпал на гейтовых промптах
и разошёлся на 10 296-токенном, flash.cu:3177-3196). Поэтому дефолт — ровно текущий буфер (16384 на нашем
линке), паритет — обязательный гейт E3 (код возврата 2 при расхождении), и FLASH_PF_PASS_ROWS — ручка, а не
«чем больше, тем лучше».

### 3.2 Пропускная способность: что может стать хуже и какое число это покажет

Три риска, все измеримые:

1. **R слишком велик** — пассов в секунду меньше, очередь растёт. Число: **prefill_rows_per_s**
   (= prefill_tokens / prefill_s из /api/stats, печатается в share.json E3) и **tasks/hour**. Критерий: rows/s
   должен вырасти (это и есть цель), tasks/hour — не ниже разброса повторов off. Если rows/s вырос, а
   tasks/hour упал — виноват R, а не пасс: R надо ограничить сверху (FLASH_PF_ROUNDS=12) и повторить.
2. **Крупный пасс удлиняет ожидание мелкой врезки**: короткий промпт, пришедший в середину 16K-пасса, ждёт его
   целиком (до 1.1 s) вместо 2048-пасса (0.62 s). Число: **TTFT p95** из agentload (и TTFT p50 на коротких
   промптах, если мерить отдельно). Если TTFT p95 вырос больше чем на 10 % при выросшем rows/s — это оно;
   лечится FLASH_PF_PASS_ROWS=8192 (два пасса на 16K вместо одного, всё ещё в 4 раза меньше 15).
3. **Дороже отмена/ретрай**: чекпоинты режима B привязаны к границам микро-батчей (FLASH_PPB_CK_SNAP), и при
   пассе 1.1 s отмена теряет до 1.1 s уже посчитанного префикса вместо 0.62 s. Число: строки re-prefill в
   логе ([chat] ... prefill ... cached) и prefill_tokens / requests (то же число, что в share.json). Рост
   prefill_tokens на задачу больше 5 % — сигнал.

Ни один из трёх рисков не меняет качество ответов — только время.

### 3.3 ITL: стойло = ровно один пасс

Инвариант даёт «декодер ждёт максимум один пасс», но не даёт сам по себе p95: он зависит от доли. При R=20 один
гэп из 21 длинный — 4.8 %, p95 остаётся на шаге декода; при R=8 — 11 %, и p95 гэпа = пасс (критерий 1.25 x
провален). Именно поэтому R ведёт guard по замеру, а не константа: в E3 видно и R (печатается в стартовой
строке и в sample.json по мере роста), и сам p95. Второй эффект ITL: при FLASH_PF_ROUND отключено окно DSHARE
после decode-вызова — если R по какой-то причине выйдет 1, декод получит 17 мс на 1.1 s пасса; это ловится
критерием и лечится R.

### 3.4 Код: что может сломаться и чем это видно

* Prefill-вызов блокирует поток планировщика до FLASH_PF_PASS_WAIT_MS (4 s). Пульс QE_HANG_S = 180 s
  (app.py:198), вызов идёт под self.beat("prefill", ...), так что ложного срабатывания нет; таймаут ожидания
  безопасен: пасс продолжается, следующий вызов его вернёт.
* Как и раньше, пасс может не успеть за вызов: ppb_more вернёт 0, сервер сделает свои R раундов — расписание не
  ломается, только реже пасс на раунд.
* qe_prefill_chunk при FLASH_PF_ROUND=0 возвращает 0 (старое поведение), при e->ppb честно отдаёт размер
  busy-пасса, иначе — pf_batch_all(...) - PFM. Если движок старый (символа нет), Admission берёт
  PASS_BOUND_CHUNK=4096 и печатает об этом строку — тихого рассинхрона нет.
* Диагностика в логе: [sched] FLASH_PF_ROUND: one prefill pass (N rows) per call, then R decode round(s) ... —
  по ней E3 проверяет, что образ несёт изменение; [sched] FLASH_PF_ROUND: R decode rounds per pass (gap p95 ... vs
  p50 ... ms) — решение guard-а при каждом изменении R (видно, куда пришёл R); [qflash] PP: slot ... micro-batches
  of <= N rows — фактический пасс (N) и число пассов на промпт. Без первой строки E3 падает: образ не тот.

## 4. E3: A/B, который решает (bench/w64/e3.sh)

### 4.1 Дизайн

* **Армы:** off = сегодняшний код; on = тот же образ + FLASH_PF_ROUND=1 (+ FLASH_PF_ROUNDS=20). Всё остальное
  идентично, флаги стенда — из E1 (PP2 23/17, FLASH_MAX_SEQS=4, MTP k=2).
* **Порядок:** R повторов (R=3), в каждом повторе оба арма, порядок внутри повтора случайный (SEED=71, можно
  повторить прогон один в один). Дрейф машины бьёт по обоим.
* **Нагрузка, item arrivals (дефолт):** 100 задач приходят **пунктами по 4** по экспоненциальному расписанию
  (средний интервал GAP=6 s, значит предложение ~2400 задач/час, ~1.25 от измеренной ёмкости), каждая задача —
  отдельный процесс agentload на один слот. Это **открытый контур**: очередь, которая при этом образуется, —
  очередь сервера, а не артефакт харнесса (при 100 задачах, закинутых сразу на 4 слота, harness queue p50 = 66-74 s
  получается арифметикой: ~25 задач на слот при задаче ~5 s). Расписание (SEED) одинаково в обоих армах.
  MODE=batch оставлен для цифры, сравнимой с E1 (1919/1738/1751 tasks/hour из PLAN-STATUS 4.1).
* **Холодный 32K** меряется один раз до нагрузки (новый случайный промпт ~30K токенов, TTFT) и один раз под
  нагрузкой (информационно).
  
### 4.2 Метрики и откуда они берутся

| метрика | источник | что решает |
| --- | --- | --- |
| tasks/hour, solved | agentload JSON (mode arrivals: сумма по задачам / окно; batch: rates.tasks_per_hour) | goodput |
| TTCS p50/p95 | tasks[].ttcs_s по решённым | хвост, который чувствует человек |
| TTFT p50/p95 | tasks[].ttfts | цена крупного пасса для врезки |
| ITL p50/p95 | сэмплер /api/stats 20 Гц: dt / прирост токенов за интервал | хвост ITL |
| long-gap share | сэмплер: эпизоды стойла (>=2 пустых интервала подряд) / выданные токены | то же, что «один пасс на 20 гэпов» (<=0.05) |
| queue wait p95 | сэмплер: max wait_s по стоящим в очереди | очередь на месте |
| prefill share | /api/stats global: prefill_s / (prefill_s + decode_s) | главный эффект A: доля времени в prefill падает |
| passes/prompt, pass rows | лог движка: [qflash] PP: slot ... micro-batches of <= N rows | подтверждение, что флаг взят и чанк = пасс |
| 32K cold | TTFT одного потокового запроса с холодным ~30K промптом | критерий приёмки |

### 4.3 Решающие числа (что печатает verdict и как читать)

| критерий | порог | если FAIL |
| --- | --- | --- |
| холодный 32K prefill | <= 2.5 s | не внедрять: значит пасс не доехал до буфера (смотреть [qflash] PP: micro-batches of <= N) |
| ITL p95 (on) | <= 1.25 x ITL p95 (off) | поднять R (guard это делает сам, но можно FLASH_PF_ROUNDS=28) и повторить |
| long-gap share | <= 0.05 | то же: R мало |
| tasks/hour | не ниже разброса повторов off (порог 0.98 x min off) | если rows/s вырос — снизить R; если нет — откат |
| prefill share | падает | значит пассов не стало меньше (проверить pass rows) |
| parity текста | идентично | не внедрять: сменился сплит prefill (FLASH_PF_PASS_ROWS выше буфера) |
| TTFT p95 | печатается, но не решает | рост > 10 % при выросшем rows/s — уменьшить FLASH_PF_PASS_ROWS до 8192 |

Ожидаемый сценарий PASS: 32K 2.0-2.6 s (было 4.4-8), passes/prompt 2 вместо 8-15, prefill share падает
заметно, rows/s растёт в 2-4 раза, tasks/hour +10..40 %, ITL p95 в пределах 1.25 x (R подстроился), TTFT p95
не хуже или чуть лучше. Числа из REF-SCHEDULER §2.1 (32K <= 2.5 s, ITL p95 <= 1.25 x, prefill строк/с >= 1.8x)
здесь и проверяются; tasks/hour «не ниже» — из §3.3.

### 4.4 Стоимость и как прогнать

~~~bash
IMG=qengine:w64-pfround bench/w64/e3.sh                  # 3 повтора, item arrivals, ~60-70 мин
R=2 IMG=qengine:w64-pfround bench/w64/e3.sh              # быстрый первый сигнал, ~40 мин
MODE=batch IMG=qengine:w64-pfround bench/w64/e3.sh       # сравнение с E1
~~~

Один арм-повтор: подъём модели ~4-5 мин, фикстуры ab.py (паритет), холодный 32K, окно нагрузки (~2-3 мин при
100 задачах), холодный 32K под нагрузкой, снятие лога и счётчиков. Всё пишется в bench/w64/results/e3_*:
e3_<arm>_r<k>_merged.json (все метрики одного прогона), e3_verdict.txt (таблица и PASS/FAIL), e3_parity_r<k>.txt,
e3_<arm>_r<k>_server.log (полный лог движка), e3_<arm>_r<k>_sample.jsonl (сырой сэмплер).

### 4.5 Что E3 не меряет (и почему это не мешает решению)

* per-agent slowdown (REF-SCHEDULER §3.1 п.5) — нужен отдельный одиночный baseline, в E3 его нет.
* starvation-count в полном определении §3.3 — очередь и паузы парковки тут не включаются (park на этой
  конфигурации выключен), queue wait p95 и TTFT p95 покрывают хвост ожидания.
* Цену пасса при 16384 строках на этом стенде — она оценочная (0.69 s на 4096 из комментария движка); E3 даст
  её косвенно через prefill_rows_per_s и 32K. Если 32K > 2.5 s — первым делом смотреть фактический pass rows.

## 5. Откуда числа и что не проверено

Числа взяты из дерева (flash_capi.cpp:4093-4109, 4101, 4104; flash.cu:3198; app.py:198, 1327-1330, 1396-1403, 1501-1503,
3166-3220, 3293-3395) и из docs/REF-SCHEDULER.md §1.3-1.4, §2.1, §3.3-3.4, docs/SM86-PROFILE.md §2.3
(10.71 + 0.424 x rows мс на шаг, ~17 мс на 4 последовательностях).

Не проверено (NOT TESTED): замеров изменения A ещё нет — их и даёт E3; стоимость пасса 16384 на этом стенде —
оценка; R на стенде — предсказание 20-25. Синтаксис обоих файлов движка и Python проверены здесь
(g++ -std=c++20 -fsyntax-only, py_compile), полная сборка, ctest и python-гейт — шаг исполнителя (§2.4).
