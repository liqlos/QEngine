# WIDTH-128-BLOCKERS-VERIFY — проверка добавок REVIEW-WIDTH-128-PLAN

Дата: 2026-12-14 · `/home/aleksei/Projects/homelab/ai/qengine` @ `d60c098` (код тот же, что `ccc820d`; d60c098 — docs-only) ·
read-only, без сборки/GPU. Проверены: docs/PLAN-WIDTH-128.md, docs/REVIEW-WIDTH-128-PLAN.md,
docs/LEVER-SUFFIX128.md и код по цитатам.

## Вердикт

Все пять добавок REVIEW — реальные места кода: B8 (kMaxBatchRows=64), B8b (gemv_w8s<8> молча режет
строки 64..127), B9 (server _buf/_dbuf=64), B10 (flash_pp:1042 и flash_capi:8152). Ошибки две:
«~80 инстансов на Q35» неверно (NT_LAUNCH даёт 48 и на Q35), а gemv.cu:1972 — не CHECK по
kMaxBatchRows (там kMaxGemvW4Tokens); после подъёма константы ветка 1967 сама режет 128 на 32-строчные.
B10 не равны: 1042 — must для PP-арма, 8152 — мягкий кламп (later). После поправок список достаточен
для старта S1/S3. Вне REVIEW остались: single-sequence match-капы flash_kernels.cuh:7281,7307,7340
(в PLAN только flash_batch.cuh) и flash_pp.cpp:946,1344 (off<64) — добавить в B4.

## 1. B8 — kMaxBatchRows=64: подтверждено

`src/common.h:67`: `constexpr int kMaxBatchRows = 64;`. CHECK'и в gemv.cu: gemv_w8 :1724; gemv_w4h
:1907 (bits==8 → gemv_q8h) и :1914 (w4); gemv_q8 :1954; gemv_w4 :1972; gemv_w16 :2006; gemv_w16h
:2028; ещё gemv.cuh:220. При m=65 первый вызов падает CHECK'ом; зовут router flash.cu:8523, PLE
:8636-8637, HC mix :7212/:7216, head :9272, head_sample :8861/:8933. Подъём константы обязателен;
от неё растут g_xpack (gemv.cu:1868), comm-буферы (flash.cu:1451, comm.cu:122) — отдельно править не
надо, но проверить. kH4MaxRows=64 (head4r.cuh:9) — не блокер: при m>64 head() уходит с h4r-ветки
(flash.cu:9245) на gemv_w8 (:9272).
Поправка: gemv.cu:1972 проверяет m <= kMaxGemvW4Tokens (32), а не kMaxBatchRows; ворота 65..128 —
`if (m > kMaxGemvW4Tokens && m <= kMaxBatchRows)` (:1967); после подъёма 128 режется 32+96→… рекурсией.
Так же w16/w16h/w4h/q8h уже умеют резать строки; единственная дыра после подъёма — gemv_w8 nw==1.

## 2. B8b — gemv_w8s<8>: подтверждено, молчаливая обрезка

gemv_w8 :1726: при m>32 && !(s_on && nw==1) режет по 32; при s_on (default 1) и nw==1 идёт в w8s.
ntiles = m<=16 ? 2 : (m+7)/8 (:1753): m=65..128 → 9..16. Обе ветки ntiles>4 — wb_hi==4 (:1764-1770)
и default WB=8 (:1772-1777) — заканчиваются else gemv_w8s_kernel<8,...>, без CHECK. В ядре
gemv_w8s_kernel<NT,...> (:1221-1334) вывод идёт `for (j=0;j<NT;j++)` (:1322), n0=8*j+...; NT=8 →
строки 64..127 не пишутся. nw==1 достижимо: VOCAB=248320 (flash.h:117/121) → tiles 15520 →
pick_warps даёт wpt=(2048+15519)/15520=1 (gemv.cu:1616); при m>64 head идёт сюда (h4r отключён).
Правка: split в gemv_w8 для nw==1 m>64 (добавить `&& m <= 64` в условие :1726) либо NT 9..16 в обеих
лестницах. Split — 0 новых инстансов; NT 9..16 — +8 на WB=8 и +8 на WB=4 (16 всего).

## 3. B9 — серверные буферы: подтверждено

server/engine.py:218-219: _buf/_dbuf = ctypes.c_int*64; вызовы :497-498 qe_spec_step и :838-839
qe_drafts. qe_spec_step пишет 1..k+1 (flash_capi.cpp:7883; k ≤ MAXP−1 из :6668; next_step ks до
e->k/lk_next :7584) — при MAXP=128 до 128 int; qe_drafts пишет min(MAXM−1, max(e->k,lk_next,...))
(:7894-7895, :9407-9410) — до 127. _bout/i*64 (engine.py:216,506) — уже PLAN B6; не забыть stride
64 в qe_step_batch (flash_capi.cpp:8627,8717 и др.). qe_capi.h:37,134 — устаревшие комментарии «64».
Триггер не только mtp-k=127: в E1 FLASH_BLK_LMAX=127 + lookup → шаг может отдать >64 токенов;
без правки — запись за ctypes-буфер (порча кучи), не abort.

## 4. B10 — PP-клампы: 1042 жёстче, 8152 мягкий

flash_pp.cpp:1042: b.park = ... || toks.size()+max(k+1,rows) > 64. Это бюджет одного take = stride
qe_step_batch (комментарий :1206); после B6 (stride 128) → 128/kMaxStepOut. Если оставить 64:
b.rows=128 → park всегда true в bg_run; bg_take вернёт пустой take, только потом bg_task — сервер
получит 0-токенный шаг. Для E1 (PP, c=1, lookup) — must; вне PP — soft.
flash_capi.cpp:8152: toks.size()+kb+1 <= 128 (2×kMaxStepOut) — только non-persistent ветка ppb_step
(при persist && pfs.empty() не исполняется). После B5 (per/rmax→128) 128 обычно пропускает полный
бюджет; режет раньше только большие kb (kb=64: 65+65>128 → один раунд). Корректность не ломает —
later; при правке 8138/8183 поднять до 2*kMaxStepOut=256.
Смежное: flash_pp.cpp:1209 (64/ahead) уже в PLAN B5; flash_pp.cpp:946,1344 (off<64) в плане нет.

## 5. NT_LAUNCH: 9 вызовов, 6 семейств, инстансы

flash.cu:408-419: ветви nt_==1..7 + безусловный else KERNEL<8>, без CHECK. Все вызовы: k_hcd_s 6914
и 7177; k_hcd_x 7172; k_hcu 7191 и 7203; k_hcd 7197 и 7200; k_moe_gu 8609; k_moe_dn 8621 → 9
сайтов, 6 семейств. Список PLAN полон.
- QFN: 6 семейств × 8 NT = 48 различных специализаций (9×8=72 вызова; hcd_s/hcu/hcd имеют по 2
  сайта — тот же шаблон на NT; ELC=true только прямые NT=1 flash.cu:7145,7148, не NT_LAUNCH).
- Q35: те же 48. NT_LAUNCH не имеет WF; сайты 8609/8621 вне #ifdef QE_Q35 (8553-8598) и дают
  default WF=0. WF 1/4/5 живут в ручных лестницах moe_wf (8575-8591), не в макросе, и закрыты
  CHECK(nt<=4) :8574. Их 128-поддержка = ещё NT5..16 × 3 WF × 3 формы (gu; dn FX=true; dn FX=false)
  = 108 новых инстансов (всего 156), но PLAN B7 разрешает оставить отказ. «~80» REVIEW неверно.
- Готовые Q35 grouped-варианты без новых NT: k_moe_gu_g<WF=0,1,4,5> (4) и
  k_moe_dn_g<FX=0/1,WF=0,1,4,5> (8) — их править (NT=4→8/16, smem); новых шаблонных аргументов нет.
  В QFN компилируется 1 gu_g; все 8 dn_g уже инстанцированы dn_g_attrs (flash.cu:2726-2733).

## 6. smem: все числа PLAN подтверждены (байт в байт; QFN если не сказано)

| kernel | NT=16 / MAXM=128 | вывод |
|---|---:|---|
| k_hcd_x<16> | 67,584 = 66.0 KiB | static >48; __launch_bounds__(224,2) не влезет; dynamic + (224,1) + attr |
| k_hcu<16> QFN / Q35 | 86,016 = 84.0 / 69,632 = 68.0 | dynamic + attr на NT 9..16 (bounds(256,1) уже 1) |
| k_moe_dn_g float / FX | 65,536 = 64.0 / 131,072 = 128 | FX >99 KiB; attr 2717-2733 без CUDA_CHECK → launch invalid argument |
| k_hcd<16> | 69,632 = 68.0 | static → dynamic (red 65,536 + red3 4,096) |
| k_moe_dn<16> non-grouped float / FX | 65,536 = 64.0 / 131,072 = 128 | PLAN даёт только float; FX-оговорка REVIEW верна (Acc long long, :6553) |
| k_jobs / k_jobs_p QFN | 86,628 / 81,508 | static >48 → dynamic; static_assert :5961 снять |
| k_moe_gu_g red | NT8 16,384; NT16 32,768 | в B2, не в B3-таблице; не блокер |

QFN: LOWRANK=320, Q35=256, HC=4 (flash.h:132-134), HCDX_LD=264 (:670); k_hcu=128*(LOWRANK+8)*2+
128*4*4; k_hcd_x=128*264*2; k_hcd=8*16*32*4*4+8*128*4. k_jobs/k_jobs_p пересчитаны (NE=512,
TOPK=10, NGRP=5, NWE=16): ksel 512×132=67,584; обе цифры сошлись.

## 7. Ранг и минимальный первый патч

Must до первого 128-арма (Q35, PP, c=1, grouped, lookup): PLAN B5+B6 (MAXM/MAXP/kMaxStepOut=128,
все stride/i*64, server _bout); B8 — kMaxBatchRows 64→128; B8b — split nw==1 или NT9..16 в w8s;
B1 — NT_LAUNCH 9..16 + CHECK и dynamic smem k_hcd_x/k_hcu/k_hcd + attrs; B2 — k_moe_gu_g NT=8
(на 128 NT=16/2-pass); B3 — k_jobs/k_jobs_p dynamic, k_moe_dn_g float attr (64 KiB); B9 — _buf/_dbuf
=128 и stride; flash_pp.cpp:1042 →128. Later: flash_capi.cpp:8152→256; Q35 non-grouped WF-лестницы
(оставить CHECK nt<=4); FX-ветка k_moe_dn_g (128 KiB split); head4r 128; k_argmax_conf_final
(PLAN B7); graph cache; flash_kernels.cuh:7281,7307,7340 и flash_pp.cpp:946,1344 (добавить в B4 —
нужны для non-PP lookup/NF-guard).

Минимальный первый патч (review-добавки): common.h:67 →128; gemv_w8 split для nw==1 m>64;
server/engine.py:218-219 →128; flash_pp.cpp:1042 →128 (и 1209/stride в том же коммите);
flash_capi.cpp:8152 →256 (можно следующим). Всё вместе с PLAN B1-B7 — иначе первый 128-шаг упадёт
на CHECK или испортит текст.
