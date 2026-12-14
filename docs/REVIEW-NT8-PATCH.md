# REVIEW-NT8-PATCH — NT=8 в k_moe_gu_g (feat/w64-pp, /tmp/w128)

Объект: незакоммиченный дифф /tmp/w128 — src/flash/flash_kernels.cuh:6800 (NT 4→8), src/flash/flash.cu:8563 и :8602 (CHECK m<=32 → 64). Прочитаны k_moe_gu_g, k_jobs/k_jobs_p, k_moe_gu, k_moe_dn_g, moe_wf/NT_LAUNCH. GPU/docker не запускались. ptxas снят на копии src: nvcc -arch=sm_86 -O3 -DNDEBUG -std=c++20 -Xptxas -v (CMake Release flags); рабочее дерево не менялось.

**Вердикт: логически NT=8 корректен для cnt ≤ MAXM=64**; до ship — страховки и замер (раздел 5). В QE_Q35 WF=1/4/5 ptxas уже даёт 255 рег. и spill.

## 1. Покрытие строк
- `cnt = rl[0]`, `nt = (cnt + 7) >> 3` (6812): при cnt=64 nt=8=NT. Все циклы по тайлам — `j < NT` и под `if (j < nt)` (6820-6829, 6860-6878, 6913-6931, 6937-6954); nt одинаков для всего блока, `break` в эпилоге только при `j >= nt`.
- `sl = 8*j + g` ≤ 63 (g = lane>>2 ∈ 0..7); чтение `rl[1 + sl]` в границах `jrow` (MAXM+1=65 слов). В эпилоге `n0 = 8*j + 2*t4` ≤ 62, `n1` ≤ 63; `jw[job*MAXM + n]` и `acth + job*MAXM*GRP + n*GRP` в границах MAXM.
- Скрытых ≤32 нет: остальные 32 — это `lane = threadIdx.x & 31`, `warp`, `nwarps=4` и `chunks`; `red[4][NT][32][4]` индексируется warp 0..3, lane 0..31 и j<NT. `col = r*8+g` при r < 2*GRP/16 ⇒ col < GRP.
- `cnt` — длина row-list job'а; k_jobs/k_jobs_p набирают её из `tt < m`, `nr <= m`; shared expert имеет все m строк, т.е. max cnt = m. `m` — полный row count шага (не prefill: ветка `pf_` вернулась на 8499). Поэтому `m <= MAXM` ⇒ `cnt <= 64`; но CHECK по m не защищает от испорченного/прямого вызова с плохим `jrow`. (`k_jobs` имеет `static_assert(MAXM <= 64)` (5961), но это ограничение row-list, не покрытие k_moe_gu_g.)

## 2. smem, регистры, occupancy
- `red[4][NT][32][4]`: 4*8*32*4*4 B = **16384 B (16 KiB)** при NT=8, было 8192 B. ptxas подтверждает `16384 bytes smem` у всех инстанциаций (non-Q35 WF0; QE_Q35 WF0/1/4/5). `QE_NF4_TABLE` добавил бы 256*4=1024 B только WF=2/3, а они в moe_wf не инстанцируются (0,1,4,5). 16384 < 49152 → **статический лимит 48 KiB соблюдён, opt-in/cudaFuncSetAttribute для k_moe_gu_g не нужен** (третий аргумент запуска 0).
- ptxas -v, sm_86, CMake Release flags; occupancy — расчёт по 65536 regs/SM, 256 regs/warp granularity, 48 warps/SM:
  - non-Q35 WF0: 96 → **178** рег., 0 spill; 5→2 blocks/SM (20→8 warps, 42→17 %).
  - QE_Q35 WF0: 96 → **168** рег., 0 spill; 5→3 blocks/SM (20→12 warps, 25 %).
  - QE_Q35 WF1: 155 → **255** рег., 16 B stack, 28/16 B spill stores/loads; 3→2 blocks (12→8 warps).
  - QE_Q35 WF4: 156 → **255** рег., те же spill/stack; QE_Q35 WF5: 157 → **255**, те же spill/stack.
- `__launch_bounds__(128)` без min-blocks: 255 — потолок, поэтому WF1/4/5 в QE_Q35 уже упёрлись в него. Это не ошибка корректности, но падение occupancy и spill требуют бенча; вариант без роста — 2-pass по тайлам как в k_moe_dn_g.

## 3. CHECK и m
- Первый `CHECK(m <= 64)` (8563) стоит до launch — ок. Второй (8602) стоит **после** launch (8601): при m>64 ядро уже запущено и недосчитает строки 64..m, только потом abort. Перенести CHECK выше launch; писать `MAXM`, а не литерал 64.
- `m` — число строк шага (Worker::moe), не число экспертов; max cnt = m у shared-expert job'а. CHECK по m достаточен лишь при инварианте k_jobs/k_jobs_p; см. страховку по cnt в разделе 5.

## 4. Другие ядра
- `k_moe_dn_g` не затронут и уже без потолка: `for (t0 = 8; t0 < cur.cnt; t0 += 8)` (7061-7068) вызывает `tile(..., t0, ...)` на каждый 8-строчный тайл; его 64 KiB dynamic shared opt-in — отдельная история, не про NT.
- `k_moe_gu` (non-grouped) шаблонный по NT, `NT_LAUNCH` покрывает 1..8 (flash.cu:408-419): без QE_Q35-ограничений он идёт до 64. Но в QE_Q35 `moe_wf` стоит явный `CHECK(nt <= 4, ...)` (8574), а fixed-point down в любом билде — `CHECK(false, ...)` при nt>4 (8617): это отказ, не тихая дыра. Других NT=4-циклов по cnt без внешнего t0-цикла grep не нашёл (остальные NT=4 — prefill с `t0 += 8*NT`).

## 5. Что добавить до ship
1. `static_assert(8 * NT >= MAXM, ...)` в k_moe_gu_g — ловит будущий рост MAXM.
2. В ядре после чтения cnt: `if (cnt > 8 * NT) __trap();` — `assert` в Release выключен (-DNDEBUG), CHECK только host; страховка от нового k_jobs/вызова.
3. Оба host-CHECK: `m <= MAXM` и до launch (дифф ниже).
4. CPU-тест возможен лишь как source/formula guard: `MAXM==64`, `8*NT>=MAXM`, `nt=(cnt+7)>>3 <= NT` для cnt=0..64, CHECK до launch. Он не исполняет kernel. Настоящий тест — GPU-паритет m=33..64 (`tests/test_batch.py` по умолчанию NS=2 не покрывает; нужен арм m=64/FLASH_BLK_LMAX=63 и m=33/45). GPU запрещён, прогон не делался.
5. QE_Q35 WF1/4/5: 255 рег. + spill (выше) — либо измерить цену на m=33..64, либо 2-pass по тайлам / другой вариант без роста NT. Функциональность это не ломает, но до ship нужно число.
6. Протухшие комментарии: 6792 «up to 4» и 8559-8562 «NT=4 … 32 rows … fix is the 2-pass» — исправлены в диффе ниже.

## 6. Предлагаемый дифф (поверх /tmp/w128, не применён)
```diff
--- a/src/flash/flash_kernels.cuh
+++ b/src/flash/flash_kernels.cuh
@@ -6789,7 +6789,7 @@
 }
 #endif
 // Grouped MoE for batched steps (m > 8): a job computes only the rows that picked its expert (jrow[job] = {count,
-// rows...}), in 8-row tiles (up to 4, the tiles past the count skipped), instead of all m rows with zero weights.
+// rows...}), in 8-row tiles (up to 8, the tiles past the count skipped), instead of all m rows with zero weights.
 // acth[job][slot][128] holds the job's rows compacted (slot = index in its row list). Per row the arithmetic is the
 // same as k_moe_gu / k_moe_dn (same k order, same per-chunk fp16 sums and fp32 flushes, jobs in list order; a skipped
 // job added +0 there), so with FLASH_MOE_DN_1W=1 a row's result does not depend on the other rows.
@@ -6798,6 +6798,7 @@
                                                   const int* __restrict__ jrow, const float* __restrict__ jw,
                                                   const __half* __restrict__ x, __half* __restrict__ acth) { QE_IDLE_PROBE_SITE;
     constexpr int NT = 8;
+    static_assert(8 * NT >= MAXM, "k_moe_gu_g: 8*NT rows must cover MAXM");
     QE_NF4_TABLE;
 #ifdef QE_Q35
     // [q35-gug-spill] the job count re-read per loop test (opaque load, not hoisted): held across the job body it was
@@ -6810,6 +6811,7 @@
     const MoeJob jb = jobs[job];
     const int* rl = jrow + job * (MAXM + 1);
     const int cnt = rl[0], nt = (cnt + 7) >> 3;
+    if (cnt > 8 * NT) __trap();
     const int r = blockIdx.x;
     const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
     const int g = lane >> 2, t4 = lane & 3;
--- a/src/flash/flash.cu
+++ b/src/flash/flash.cu
@@ -8556,11 +8556,8 @@
     auto moe_wf = [&]<int WF>() {
         if (grouped) {
             static const int gy1 = env_int("FLASH_MOE_GY", 320);
-            // [w64] k_moe_gu_g tiles the rows in 8-row groups with NT=4, i.e. it covers 32 rows of the job list; a list
-            // longer than that left acth[job][32..] unwritten and k_moe_dn_g read zeros - the row silently lost the whole
-            // MoE sublayer (docs/REVIEW-PR1.md B1). Reachable with 16 slots or a large kb. Refuse loudly until the tile
-            // ladder grows (the fix is the 2-pass structure k_moe_dn_g already uses).
-            CHECK(m <= 64, "grouped MoE up-projection covers 64 rows of a job list; m=%d (docs/REVIEW-PR1.md B1) - lower the slot count or FLASH_MTP_K", m);
+            // [w64] k_moe_gu_g tiles the rows in 8-row groups with NT=8: it covers MAXM rows of the job list (docs/REVIEW-PR1.md B1).
+            CHECK(m <= MAXM, "grouped MoE up-projection covers MAXM rows of a job list; m=%d (docs/REVIEW-PR1.md B1) - lower the slot count or FLASH_MTP_K", m);
             k_moe_gu_g<WF><<<dim3(2 * GRP / 16, std::min(maxj, gy1 > 0 ? gy1 : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
             KCHK("k_moe_gu_g");
             if (dn_fx_) k_moe_dn_g<true, WF><<<H / 16, 256, dn_g_smem<true, WF>(), st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
@@ -8598,8 +8595,8 @@
 #endif
     if (grouped) {
         static const int gy = env_int("FLASH_MOE_GY", 320);  // job blocks (loop past it)
+        CHECK(m <= MAXM, "grouped MoE up-projection covers MAXM rows of a job list; m=%d (docs/REVIEW-PR1.md B1)", m);
         k_moe_gu_g<<<dim3(2 * GRP / 16, std::min(maxj, gy > 0 ? gy : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
-        CHECK(m <= 64, "grouped MoE up-projection covers 64 rows of a job list; m=%d (docs/REVIEW-PR1.md B1)", m);  // [w64] same hole as above
         KCHK("k_moe_gu_g");
         if (dn_fx_) k_moe_dn_g<true><<<H / 16, 256, dn_g_smem<true, 0>(), st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
         else k_moe_dn_g<false><<<H / 16, 256, dn_g_smem<false, 0>(), st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
```

Дифф собран из копии /tmp/nt8-propsrc; в /tmp/w128 не применялся. Проверка компиляции: обе сборки (non-Q35 и QE_Q35) с NT=8 и NT=4 собраны nvcc без ошибок; цифры ptxas выше.
