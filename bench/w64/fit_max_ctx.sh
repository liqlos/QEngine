#!/usr/bin/env bash
# fit_max_ctx.sh - empirical --max-ctx fit for the PP (mode B) setup.
#
# In PP the KV pool is exactly ceil(--max-ctx / 512) * 512 tokens (flash.cu:3120-3121, FLASH_KV_AUTO is PP-excluded
# at flash.cu:3127), so --max-ctx is the only pool lever; the per-slot cap is pool / FLASH_MAX_SEQS
# (FLASH_SLOT_CAP_PCT=100). This script boots the engine at a candidate --max-ctx on the real checkpoint, waits for
# /health (idle, before any request), reads the free VRAM per card (nvidia-smi, cross-checked against
# /api/stats parallel.vram[]), and walks the candidate ladder down from the largest value, stopping at the largest
# --max-ctx that still leaves the per-card reserve free with every expert group resident.
#
#   bench/w64/fit_max_ctx.sh                 # production-like ladder 1024K .. 640K
#   DRY_RUN=1 bench/w64/fit_max_ctx.sh       # print the docker run line only
#   CAND="1024K 896K 768K" TARGET0=2.5 TARGET1=1.8 bench/w64/fit_max_ctx.sh
#
# The production engine must be stopped first (it holds both cards): the pre-flight refuses to run otherwise.
# One boot costs ~1.5-3 min (weight load from the page cache); the default ladder is 7 boots in the worst case.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-qengine:w64-r21}
MODELS=${MODELS:-$HOME/Projects/homelab/ai/models}
MODEL=${MODEL:-$MODELS/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207}
CORPUS=${CORPUS:-$HOME/Projects/homelab/ai/qengine/corpus}
SLOTS=${SLOTS:-8}
LAYERS=${LAYERS:-23,17}
MARGIN=${MARGIN:-3072,2560}
SLOT_CAP_PCT=${SLOT_CAP_PCT:-100}
TARGET0=${TARGET0:-2.5}          # GB free on GPU0 after the load (SETUP-VRAM-RESERVE.md: >= ~2.5)
TARGET1=${TARGET1:-1.8}          # GB free on GPU1 after the load (SETUP-VRAM-RESERVE.md: >= ~1.8)
MIN_FREE_START=${MIN_FREE_START:-20000}   # MB free per card required before a boot (the prod engine is stopped)
CAND=${CAND:-"1024K 960K 896K 832K 768K 704K 640K"}
PORT=${PORT:-18160}
SPORT=${SPORT:-18161}
HEALTH_S=${HEALTH_S:-900}
NAME=${NAME:-qe-fit}
DRY_RUN=${DRY_RUN:-0}
OUT=${OUT:-$HOME/qe-bench/fit_max_ctx/$(date +%Y%m%d-%H%M%S)}
EXTRA_ENV=${EXTRA_ENV:-}

mkdir -p "$OUT"
t0_all=$(date +%s)
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap 'cleanup; exit 143' TERM INT

MODEL_REL=${MODEL#$MODELS/}
envs=(-e "QE_MODEL=/app/models/$MODEL_REL" -e QE_CORPUS_FILE=/corpus/replies.txt
  -e FLASH_PAR=pp -e "FLASH_PP_LAYERS=$LAYERS" -e "FLASH_MAX_SEQS=$SLOTS" -e FLASH_BATCH_K1_N=0
  -e FLASH_PP_LOOKUP=1 -e FLASH_MTP_K=2 -e FLASH_SLOT_CAP_PCT="$SLOT_CAP_PCT"
  -e FLASH_CORPUS=33554432 -e FLASH_CORPUS_MIN=8 -e FLASH_CORPUS_SCAN=8388608
  -e FLASH_KV_ARCHIVE_GB=12 -e FLASH_EC_RECLAIM_S=900 -e FLASH_EVICT_MIN_IDLE_S=900
  -e FLASH_LK_SHADOW=0 -e FLASH_RETURN_ORDER=0 -e FLASH_EC_RECLAIM_AWAY_S=0 -e FLASH_PREFIX_GB=0.5
  -e "FLASH_EC_MARGIN_MB=$MARGIN")
for kv in $EXTRA_ENV; do envs+=(-e "$kv"); done

cand_tokens() {   # 1024K -> 1048576, 1M -> 1048576, raw digits -> as is
  case "$1" in
    *K|*k) echo $(( ${1%[Kk]} * 1024 )) ;;
    *M|*m) echo $(( ${1%[Mm]} * 1048576 )) ;;
    *)     echo "$1" ;;
  esac
}

free_mb() {   # free MB of card $1 from nvidia-smi (ground truth)
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' '
}

preflight() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "[fit] DRY_RUN: skipping the free-VRAM pre-flight"
    return 0
  fi
  local f0 f1
  f0=$(free_mb 0); f1=$(free_mb 1)
  echo "[fit] free VRAM before the run: GPU0 ${f0:-?} MB, GPU1 ${f1:-?} MB (need >= $MIN_FREE_START each)"
  if [ "${f0:-0}" -lt "$MIN_FREE_START" ] || [ "${f1:-0}" -lt "$MIN_FREE_START" ]; then
    echo "[fit] REFUSING: the cards are busy - stop the production engine first, e.g."
    echo "        docker stop gpu-broker-qengine   (or unload the model in the broker)"
    exit 2
  fi
  if [ ! -e "$CORPUS/replies.txt" ]; then
    echo "[fit] note: $CORPUS/replies.txt is missing, the lookup corpus will be empty (fine for a memory fit)"
  fi
}

measure() {   # prints: pool tokens | free0 | free1 | hb0 | hb1 | mml | seqs | kvpool
  curl -fsS --max-time 20 "http://127.0.0.1:$PORT/v1/models" > "$OUT/models-$CUR.json" 2>/dev/null || : > "$OUT/models-$CUR.json"
  curl -fsS --max-time 20 "http://127.0.0.1:$SPORT/api/stats" > "$OUT/stats-$CUR.json" 2>/dev/null || : > "$OUT/stats-$CUR.json"
  python3 - "$OUT/models-$CUR.json" "$OUT/stats-$CUR.json" <<'PY'
import json, sys
def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}
m = (load(sys.argv[1]).get("data") or [{}])[0]
e = load(sys.argv[2])
eng = e.get("engine") or {}
vram = (e.get("parallel") or {}).get("vram") or []
hb = [int(v.get("host_backed_mb", 0)) + int(v.get("fx_given_back_mb", 0)) for v in vram]
print(eng.get("pool_tokens", -1),
      int(vram[0].get("free_mb", -1)) if len(vram) > 0 else -1,
      int(vram[1].get("free_mb", -1)) if len(vram) > 1 else -1,
      hb[0] if len(hb) > 0 else -1,
      hb[1] if len(hb) > 1 else -1,
      m.get("max_model_len", -1), m.get("max_num_seqs", -1), m.get("kv_pool_tokens", -1))
PY
}

boot() {   # $1 = --max-ctx candidate
  CUR=$1
  cleanup
  rm -rf "$OUT/cache-$CUR"; mkdir -p "$OUT/cache-$CUR"
  if [ "$DRY_RUN" = 1 ]; then
    echo "[fit] DRY_RUN: docker run $IMAGE --max-ctx $CUR --vision 1 --mtp-k 2 (slots=$SLOTS margin=$MARGIN layers=$LAYERS)"
    return 2
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --gpus all --ipc host --ulimit memlock=-1:-1 --shm-size 8g \
    -p "127.0.0.1:$PORT:8080" -p "127.0.0.1:$SPORT:9393" \
    -v "$MODELS:/app/models:ro" -v "$CORPUS:/corpus" -v "$OUT/cache-$CUR:/root/.cache/qengine" \
    "${envs[@]}" "$IMAGE" --max-ctx "$CUR" --vision 1 --mtp-k 2 --metrics-host 0.0.0.0 > "$OUT/docker-$CUR.txt" 2>&1
  local i ready=0
  for i in $(seq 1 $(( HEALTH_S / 3 ))); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
    docker inspect "$NAME" >/dev/null 2>&1 || break
    sleep 3
  done
  docker logs "$NAME" > "$OUT/engine-$CUR.log" 2>&1 || true
  if [ "$ready" != 1 ]; then
    echo "[fit] $CUR: the engine did not reach /health (see $OUT/engine-$CUR.log)"
    return 1
  fi
  return 0
}

NEED0=$(awk -v g="$TARGET0" 'BEGIN{printf "%d", g*1024}')
NEED1=$(awk -v g="$TARGET1" 'BEGIN{printf "%d", g*1024}')
preflight
echo "[fit] image=$IMAGE model=$MODEL_REL slots=$SLOTS layers=$LAYERS margin=$MARGIN"
echo "[fit] targets: GPU0 >= ${TARGET0} GB, GPU1 >= ${TARGET1} GB free after the load, host_backed_mb == 0"
printf '%-8s %-9s %-9s %-9s %-9s %-9s %-8s %-8s %s\n' ctx pool nv0_mb nv1_mb hb0 hb1 mml seqs verdict
echo "-----------------------------------------------------------------------------------------------"

CHOSEN=""
CHOSEN_CAP=""
for c in $CAND; do
  toks=$(cand_tokens "$c")
  pool=$(( (toks + 511) / 512 * 512 ))
  exp_cap=$(( pool / SLOTS ))
  boot "$c"
  brc=$?
  if [ "$brc" = 2 ]; then
    printf '%-8s %-9s %-9s %-9s %-9s %-9s %-8s %-8s %s\n' "$c" "$pool" - - - - "$exp_cap" "$SLOTS" "dry-run"
    continue
  fi
  if [ "$brc" != 0 ]; then
    printf '%-8s %-9s %-9s %-9s %-9s %-9s %-8s %-8s %s\n' "$c" "$pool" - - - - - - "boot failed"
    continue
  fi
  nv0=$(free_mb 0); nv1=$(free_mb 1)
  read -r e_pool s_free0 s_free1 hb0 hb1 mml seqs kvp <<<"$(measure)"
  verdict="pass"
  if ! [ "${nv0:-0}" -ge "$NEED0" ] 2>/dev/null; then verdict="free GPU0"; fi
  if [ "$verdict" = pass ] && ! [ "${nv1:-0}" -ge "$NEED1" ] 2>/dev/null; then verdict="free GPU1"; fi
  [ "${hb0:-1}" = 0 ] && [ "${hb1:-1}" = 0 ] || { [ "$verdict" = pass ] && verdict="experts in host"; }
  [ "${seqs:-0}" = "$SLOTS" ] || { [ "$verdict" = pass ] && verdict="max_num_seqs=${seqs:-?}"; }
  [ "${mml:-0}" = "$exp_cap" ] || verdict="$verdict; mml=${mml:-?} (cap $exp_cap not applied)"
  printf '%-8s %-9s %-9s %-9s %-9s %-9s %-8s %-8s %s\n' "$c" "${e_pool:-$pool}" "$nv0" "$nv1" "${hb0:-?}" "${hb1:-?}" "${mml:-?}" "${seqs:-?}" "$verdict"
  if [ "$verdict" = pass ] && [ -z "$CHOSEN" ]; then
    CHOSEN=$c
    CHOSEN_CAP=$exp_cap
  fi
  cleanup
done

echo "-----------------------------------------------------------------------------------------------"
if [ -z "$CHOSEN" ]; then
  echo "[fit] no candidate passed. Either raise FLASH_EC_MARGIN_MB headroom / lower TARGET0,TARGET1, or the"
  echo "      reserve is already unreachable at the smallest candidate: check $OUT/engine-*.log."
  exit 1
fi
echo "[fit] chosen: --max-ctx $CHOSEN  ->  pool $(( ( $(cand_tokens "$CHOSEN") + 511 ) / 512 * 512 )) tokens," \
     "cap $CHOSEN_CAP per slot ($SLOTS slots), FLASH_EC_MARGIN_MB=$MARGIN"
{
  printf 'MAX_CTX=%s\n' "$CHOSEN"
  printf 'POOL_TOKENS=%s\n' "$(( ( $(cand_tokens "$CHOSEN") + 511 ) / 512 * 512 ))"
  printf 'CAP_PER_SLOT=%s\n' "$CHOSEN_CAP"
  printf 'SLOTS=%s\n' "$SLOTS"
  printf 'FLASH_EC_MARGIN_MB=%s\n' "$MARGIN"
  printf 'TARGET0_GB=%s\n' "$TARGET0"
  printf 'TARGET1_GB=%s\n' "$TARGET1"
} > "$OUT/chosen.env"
echo "[fit] $OUT/chosen.env written; total $(( $(date +%s) - t0_all )) s"