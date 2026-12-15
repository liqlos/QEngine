# WIDTH-CONFOUND-AUDIT — m-зависимые численные ветки 45–49

2026-12-14 · `/home/aleksei/Projects/homelab/ai/qengine` @ `d60c098` (старые плечи — дерево `0495631`), только чтение; docker/GPU не запускались.
Прочитаны `docs/W64.md` §3, `docs/REVIEW-WIDTH-PARITY.md`, `docs/WIDTH-DECISION-MATRIX.md`, `docs/ROW64-CEILING.md`@0495631
и исходники `src/flash`, `src/kernels`, `src/model.h`. Строки — HEAD; если у 0495631 отличие (QE_DEC_GEMM, hc), оно отмечено.
Сокращения: `flash.cu` — `src/flash/flash.cu`; `flash_kernels.cuh`, `flash_batch.cuh` — там же; `gemv.cu`, `gemv_x.cu`, `comm.cu` — `src/kernels/`; `model.h` — `src/`.

## 1. Вывод

1. **Порога в коде на 46–48 строках нет.** В `src/flash` нет сравнения `m`/`rows` с 46/47/48; ближайшие
   пороги — 32→33 (`kMaxGemvW4Tokens`), 41 (`ceil(m/8)=6` для 41..48), **49** (`ceil(m/8)=7`), 64/65
   (`MAXM`, `kH4MaxRows`). Это и есть ответ на «boundary before 49»: её нет в условиях ветвлений.
2. **Все реальные переключения в 45–49 впервые срабатывают на 49** — одна семья `ceil(m/8)=7`:
   `NT_LAUNCH` (HC), `w4hx`, `w8s`, хвосты `gemv_w8/w16` после split 32→`m−32=17`. При 45/47/48 те же
   NT=6 и те же ветки, что у 41/45 (d_w40 и e_w44 — 4/4). Они могут объяснить 49 (и 57–64), не 47/48.
3. **Единственная активная m-зависимая numerics без порога — split `k_moe_dn_g` по 8 варпам**
   (`nwj=8`, `jb0=warp*nj/nwj`): `nj` растёт с m, fp32-порядок сумм меняется. Она может дать градиент
   45→47/48 через near-tie, а не ступень; снимается `FLASH_MOE_DN_1W=1` (или `FLASH_BATCH_INVARIANT=1`).
4. **QE_DEC_GEMM** (`33` у старых → `0` у NEW) — не порог 45–49: он меняет арифметику всех m≥33, а на 49
   три старых значения 33/0/65 дали одинаковые 0/4. Это конфаунд retest'а для 47/48, а не объяснение границы.
5. Остальные названные ветки в старых плечах не исполнялись: DeltaNet `m>=16` — только `pf_`; comm/TP
   exchange — PP `p_.ngpu=1`; router/DeltaNet K-split — `bnseg_=1`; либо срабатывают далеко от 45–49
   (`hcx=9`, `qd_mint` m≥11, `isel_cap` далеко ниже 45, `idx_local_threads` 65).

## 2. Ветки: порог, file:line, экспозиция старых плеч

Env старых плеч: `FLASH_BLK_LMAX=46/47/48/63` (m=47/48/49/64), lookup on, `FLASH_MTP_K=2`, PP `23/17`, c=1,
`FLASH_MOE_G` default 9, `FLASH_MOE_DN_FX`/`FLASH_ATTN_CHUNK` unset ⇒ `dn_fx_=0`, `FLASH_BATCH_INVARIANT` unset,
`FLASH_ATTN_DEC=1`, `FLASH_DEC_INV=1`, `FLASH_HCDX=9`, `FLASH_ROUTER_KS=2`, `FLASH_DNAB_KS=4`.

| ветка | порог / условие | file:line | старые плечи | порог 45→49? |
|---|---|---|---|---|
| QE_DEC_GEMM | у 0495631 `R=33` (HEAD `0`); `m>=R && rows_cap_>32` | `model.h:790,793,800`; `model.cpp:2282,2415,2529` | ДА: m=41,45,47,48,49,64 (`rows_cap_=64`) | нет (33); §3 |
| k_moe_gu_g hole | `constexpr int NT=4`; циклы по j<4; shared-job cnt=m | `flash_kernels.cuh:6800`; `flash.cu:8563,8602` | ДА: любой m≥33; предмет B1, по условию не причина; NEW NT=8 | — |
| NT_LAUNCH (HC) | `nt=ceil(m/8)`: 6→7@49, 7→8@57 | `flash.cu:408-418`; calls 7172,7177,7191,7197,7200 | ДА все; 45–48 NT=6, 49 NT=7 | только 49 |
| hcx / hc_dec_max | `m>=9`; `m<=hc_dec_max=64` (old `hcs=m<=MAXM`) | `flash.cu:7085-7088,7129,7171`; `flash_ycond.h:31-36` | ДА все (m≥9); флага `FLASH_HC_DEC_MAX` в 0495631 не было | нет (9/64) |
| w4hx | `m>32`; mode: `m<=32?3: tiles<=320?2:0`; `NT=(m+7)/8` | `gemv.cu:1913,1929,1934`; `gemv_x.cu:908,917,922,926,941,956` | ДА все≥33, вкл. прямые вызовы из `gdn_b` | только 49 (и 33) |
| w8s ntiles | `ntiles = m<=16?2:(m+7)/8`; split `m>32` | `gemv.cu:1726,1753,1764-1776` | ДА при `nw==1` | только 49 |
| gemv_w8/w16 tail | split 32; `m−32=13..16→17`; `ntiles` 2→3 / `<=16`→`<=24` | `gemv.cu:1726,2008,2015-2026,2030-2043` | ДА (w16; w8 при `nw>1`) | только 49 |
| w4h fallback tail | если w4hx=false: 32+`m−32`; `ntt=(m−32+7)/8` 2→3 | `gemv.cu:1918-1922,1929` | ДА при fallback | только 49 |
| MoE-dn split | `nwj=8`, `jb0=warp*nj/nwj` | `flash_kernels.cuh:6982-6983` | ДА все; dn_fx_=0, `FLASH_MOE_DN_1W=0` | нет; непрерывно по `nj` |
| qsa `m>8` | `m>8` (idx_prep_rows, x16, tc2) | `flash.cu:7551,7641,7666-7670` | НЕТ: batched PP идёт `qsa_b`, всегда `k_qsa_dec` (`flash_batch.cuh:575-643`); `dec_inv=1` режет x16/tc | 9 |
| qd_mint | `NKV*rows*splits > 2*nsm`: 2·rows·8 > 2·82 | `flash.cu:493-502`; `flash_batch.cuh:642` | ДА все: mint=+16 | нет (rows≥11) |
| kv1_dec | `rows>16` | `flash.cu:488-491`; `flash_batch.cuh:639` | ДА все | нет (17) |
| DeltaNet `m>=16` | `m>=16` только в `gdn()` при `pf_` | `flash.cu:7398,7406` | НЕТ: decode идёт `gdn_b`; `qkp=9` один для всех; `abn` требует `bnseg_>=2` (`flash_batch.cuh:550-556`) | 9/16/17 |
| router K-split | `bnseg_>=2 && 9<=m<=32` | `flash.cu:8518-8520` | НЕТ: c=1 ⇒ nseg=1, и m>32 | 9..32 |
| comm/allreduce, TP | `m>32`; allreduce/`allreduce_hc_ok` | `comm.cu:1839,1975,2195,2346`; `flash.cu:7284,7250,7291` | НЕТ: PP stage `p_.ngpu=1`, `hc_write` swap; лог «decode collectives none across cards»; TP exchange `p_.ngpu>1` skipped | 32 всё равно |
| idx_local_threads | `rows>MAXM` (64) | `flash.cu:7511-7513` | ДА все: 45–49 → 1024 | 65 |
| idx select seg | `iseg*m <= isel_cap_` | `flash_batch.cuh:618-628`; `flash.cu:4004-4015` | НЕТ: лог `iseg=105`, `isel_cap_=nb·82`≤~328 ⇒ false; все → `k_idx_select` | ≪45 |
| kMaxSpecK=7 | черновики на сегмент, не m | `ops.cuh:283`; `model.cpp:2524` | old `MTP_K=2`≤7; не m | нет |
| kH4MaxRows=64 | `m<=kH4MaxRows` (head4r) | `head4r.cuh:8-9`; `flash.cu:8854,8926,9245` | ДА все, одна ветка | 65 |
| argmax_final | `m>32 ? 64 : 32` threads | `ops.cu:2492`; calls `flash.cu:9264,9285` | ДА все m>32 → 64; `k_argmax_conf_final` off под PP | 33 |
| grouped MoE | `FLASH_MOE_G=9`, `m>=9`, `rv!=2`, `m>1` | `flash.cu:8502-8504,8526` | ДА все → grouped | 9 |

Чего нет: порогов 46–48; `FLASH_ROWS_GEMV` (`g_rows_min`, default `MAXM+1=65`, `flash.cu:507`) в старых плечах off;
`FLASH_BATCH_INVARIANT` в 0495631 отсутствует и unset; `FLASH_ATTN_CHUNK=0` ⇒ `dn_fx_=0`.

## 3. QE_DEC_GEMM: что именно изменилось и конфаунд

- В `0495631` (`w64-dec33`, `w64-row64`) `model.h:790` — `env_int("QE_DEC_GEMM", 33)`. В `forward_batch`/`mtp_batch`
  действует `RowsCap(rows_cap_, kMaxBatchRows=64)` (`model.cpp:2282,2415,2529`), поэтому `dec_gemm_rows(m)` =
  `m>=33 && 64>32` истинно для **всех** m≥33: 41,45,47,48,49,64. `mm4` (`model.h:800`) уводит W4-слои из
  `gemv_w4h`/`matmul` в `gemm_w4` (prefill W4A8/GEMM); прямые `gemv_w4h` в `gdn_b` при этом остаются, но >32 → w4hx.
- `59b0c06` (08:51) сменил дефолт `33 → MAXM+1` (=65, off для m≤64); `6529888` (09:58) сменил литерал
  `MAXM+1 → 0`. **Поведение относительно 59b0c06 не изменилось: MAXM+1 и 0 одинаково off для m≤64.**
  Реальная смена old→NEW — это `33→off` из 59b0c06, а не 6529888. 6529888 заодно добавил `CHECK(m<=32)`
  в обеих точках `k_moe_gu_g` (`flash.cu:8563,8602`) — B1; NEW с NT=8 должен поднять CHECK до `m<=64`.
- **Конфаунд retest'а — да.** old=33 и QE-путь активен на всех 33+; NEW=0 и путь выключен. Если NEW вернёт 47/48,
  восстановление нельзя без контроля приписать лечению дыры. Контроль — **`r_e48_g33`** (NEW `w64-w128`, LMAX=48,
  `QE_DEC_GEMM=33`): 4/4 ⇒ сдвиг дефолта объясняет; 0/4 ⇒ не объясняет (остаток — другой потолок). Для 49 старые
  `d_w48_def/nodecgemm/dec65` (33/0/65) все 0/4 и тексты 4/4 между собой ⇒ на 49 QE_DEC_GEMM уже снят; для 47/48 пробы нет.
- Внутри 45–49 у QE-пути нет порога: `gemm_w4` для t=33..64 даёт те же `ceil(t/32)=2`, `ceil(t/64)=1`, а
  `gemm_tune_on()` ключует bucket=64 для всего 33..64 (`gemm.cu:4484-4494,4500-4504`), т.е. одна конфигурация на запуск.
  QE-путь может менять near-tie вероятность (разный tune на разных запусках), но не даёт дискретной ступени 45→49.

## 4. Подозреваемые по порядку (после NT=8; B-гейты — WIDTH-DECISION-MATRIX §4)

1. **QE_DEC_GEMM default 33→off** — первый конфаунд; контроль `r_e48_g33`. Для 49 убит старыми 33/0/65; для
   47/48, если NEW их вылечит, без g33 нельзя отличить лечение дыры от выключения GEMM.
2. **49-only NT=7** (`NT_LAUNCH` HC + w4hx + w8s + tail gemv) — единственные код-пороги в диапазоне. Контроль:
   `r_e47` (LMAX=47→m=48, NT=6); если он <4/4, 49-порог не объясняет 48 (и `r_w40` уже 4/4 при NT=6).
   Если r_e47=4/4, а r_e48<4/4 — это подозреваемый №1 на 49.
3. **`k_moe_dn_g` 8-варповый split** (`jb0=warp*nj/8`) — единственная активная numerics без порога. Контроль:
   тот же LMAX + `FLASH_MOE_DN_1W=1` (одна варпа, list order; строка не зависит от других строк), либо
   `FLASH_BATCH_INVARIANT=1` (dn_fx_=1; но он шире: ещё qd_mint=-v, kv1=true, g_rows=off). Если паритет не
   меняется — split снят; если вернулся — причина в порядке сумм (near-tie), а не в пороге.
4. **k_moe_gu_g hole** по условию не причина; его лечит NT=8. Если NEW-армы 47/48/49/64 зелёные — вопроса нет.
5. `qd_mint`, `kv1_dec`, `isel_cap`, `idx_local_threads`, `hcx`, `hc_dec_max`, `kMaxSpecK`, head4r, DeltaNet,
   router/comm/TP — все либо одна ветка на 45–49, либо не исполняются (таблица §2); тестировать их не нужно.
