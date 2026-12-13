#!/usr/bin/env bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ARM=${ARM:?}
IMAGE=${IMAGE:-qengine:2.1.0-vision-lk6}
OUT=${OUT:-$HOME/qe-bench/memexp/$ARM}
PROMPTS=${PROMPTS:-$HERE/p80.json}
PLAN=${PLAN:-base:4,hog:4,base:4}
EVICT=${EVICT:-750}
BURN=${BURN:-0}
HOGMB=${HOGMB:-560}
MAXTOK=${MAXTOK:-1200}
CONC=${CONC:-5}
EXTRA_ENV=${EXTRA_ENV:-}
MARGIN=${MARGIN:-256,1280}
LAYERS=${LAYERS:-22,18}
PORT=${PORT:-18160}
NAME=qe-mx-$ARM
MODELS=$HOME/Projects/homelab/ai/models
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap 'cleanup; exit 143' TERM INT
trap cleanup EXIT
[ -e "$OUT/res.json" ] && OUT="${OUT}_$(date +%s)"; mkdir -p "$OUT/cache" "$OUT/corpus"
if [ "${CORPUS_LINES:-0}" -gt 0 ]; then head -n "$CORPUS_LINES" ~/Projects/homelab/ai/qengine/corpus/replies.txt > "$OUT/corpus/replies.txt"; else : > "$OUT/corpus/replies.txt"; fi
envs=(-e QE_MODEL=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212 -e QE_CORPUS_FILE=/corpus/replies.txt
  -e FLASH_PAR=pp -e FLASH_PP_LAYERS=$LAYERS -e FLASH_MAX_SEQS=5 -e FLASH_BATCH_K1_N=0 -e FLASH_PP_LOOKUP=1 -e FLASH_MTP_K=2
  -e FLASH_CORPUS=33554432 -e FLASH_CORPUS_MIN=8 -e FLASH_CORPUS_SCAN=8388608 -e FLASH_KV_ARCHIVE_GB=12
  -e FLASH_EC_RECLAIM_S=900 -e FLASH_EVICT_MIN_IDLE_S=900 -e FLASH_LK_SHADOW=0 -e FLASH_RETURN_ORDER=0
  -e FLASH_EC_RECLAIM_AWAY_S=0 -e FLASH_PREFIX_GB=0.5 -e FLASH_EC_MARGIN_MB=$MARGIN)
for kv in $EXTRA_ENV; do envs+=(-e "$kv"); done
cleanup
t0=$(date +%s)
docker run -d --name "$NAME" --gpus all --ipc host --ulimit memlock=-1:-1 --shm-size 8g -p 127.0.0.1:$PORT:8080 -p 127.0.0.1:${SPORT:-18161}:9393 \
  -v "$MODELS:/app/models:ro" -v "$OUT/corpus:/corpus" -v "$OUT/cache:/root/.cache/qengine" \
  "${envs[@]}" "$IMAGE" --max-ctx ${MAXCTX:-1M} --vision 1 --mtp-k 2 --metrics-host 0.0.0.0 > "$OUT/docker.txt" 2>&1
ready=0
for _ in $(seq 1 400); do
  curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  docker inspect "$NAME" >/dev/null 2>&1 || break
  sleep 3
done
echo "[mx] $ARM ready=$ready start_s=$(( $(date +%s) - t0 ))"
if [ "$ready" != 1 ]; then docker logs "$NAME" > "$OUT/engine.log" 2>&1; exit 1; fi
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader > "$OUT/vram_start.txt"
python3 "$HERE/memexp.py" --base http://127.0.0.1:$PORT --prompts "$PROMPTS" --conc "$CONC" --max-tokens "$MAXTOK" \
  --tag "$ARM" --stats http://127.0.0.1:${SPORT:-18161}/api/stats --card ${CARD:-0} --hog "$HERE/hog" --container "$NAME" --plan "$PLAN" --evict-mb "$EVICT" --burn "$BURN" --hog-extra-mb "$HOGMB" --idle-s "${IDLE_S:-20}" --sample-s "${SAMPLE_S:-2}" --out "$OUT/res.json" | tee "$OUT/res.txt"
docker logs "$NAME" > "$OUT/engine.log" 2>&1
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader > "$OUT/vram_end.txt"
