#!/usr/bin/env bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ARM=${ARM:?}
IMAGE=${IMAGE:-qengine:2.1.0-vision-lk3}
OUT=${OUT:-$HOME/qe-bench/lookup/$ARM}
PROMPTS=${PROMPTS:?}
CORPUS_LINES=${CORPUS_LINES:-9000}
LOOKUP=${LOOKUP:-1}
EXTRA_ENV=${EXTRA_ENV:-}
ROUNDS=${ROUNDS:-3}
MAXTOK=${MAXTOK:-500}
PORT=18095
NAME=qe-lk-$ARM
MODELS=$HOME/Projects/homelab/ai/models
SEED=$HOME/Projects/homelab/ai/broker/var/qengine-cache
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT
rm -rf "$OUT"; mkdir -p "$OUT/cache" "$OUT/corpus"
rsync -a --exclude logs/ --exclude locks/ "$SEED"/ "$OUT/cache"/
head -n "$CORPUS_LINES" ~/qe-corpus/replies.txt > "$OUT/corpus/replies.txt"
envs=(-e QE_MODEL=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207 -e QE_CORPUS_FILE=/corpus/replies.txt
  -e FLASH_PAR=pp -e FLASH_PP_LAYERS=22,18 -e FLASH_MAX_SEQS=8 -e FLASH_BATCH_K1_N=0 -e FLASH_PP_LOOKUP=$LOOKUP -e FLASH_MTP_K=5
  -e FLASH_CORPUS=33554432 -e FLASH_CORPUS_MIN=8 -e FLASH_CORPUS_SCAN=8388608 -e FLASH_KV_ARCHIVE_GB=16
  -e FLASH_EC_RECLAIM_S=900 -e FLASH_EVICT_MIN_IDLE_S=${EVICT_IDLE:-0} -e FLASH_PREFIX_GB=0.5 -e FLASH_EC_MARGIN_MB=256,1280 -e FLASH_LK_STATS=1 -e FLASH_LK_STATS_EVERY=512)
for kv in $EXTRA_ENV; do envs+=(-e "$kv"); done
cleanup
t0=$(date +%s)
docker run -d --name "$NAME" --gpus all --ipc host --ulimit memlock=-1:-1 --shm-size 8g -p 127.0.0.1:$PORT:8080 \
  -v "$MODELS:/app/models:ro" -v "$OUT/corpus:/corpus" -v "$OUT/cache:/root/.cache/qengine" \
  "${envs[@]}" "$IMAGE" --max-ctx 1M --vision 1 --mtp-k 2 > "$OUT/docker.txt" 2>&1
ready=0
for _ in $(seq 1 400); do
  curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  docker inspect "$NAME" >/dev/null 2>&1 || break
  sleep 3
done
echo "[lk] $ARM ready=$ready start_s=$(( $(date +%s) - t0 ))"
[ "$ready" = 1 ] || { docker logs "$NAME" > "$OUT/engine.log" 2>&1; exit 1; }
if [ "${HOLD:-0}" != 0 ]; then sleep "$HOLD"; exit 0; fi
python3 "$HERE/lkab.py" --base http://127.0.0.1:$PORT --prompts "$PROMPTS" --conc "${CONC:-8}" --rounds "$ROUNDS" --max-tokens "$MAXTOK" ${TEMP:+--temperature $TEMP} --out "$OUT/ab.json" | tee "$OUT/ab.txt"
docker logs "$NAME" > "$OUT/engine.log" 2>&1
grep -a "corpus-file\] loaded" "$OUT/engine.log" | head -2
