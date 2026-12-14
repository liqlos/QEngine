#!/bin/bash
# bench/w64/corpus_pp.sh - does the reply corpus FILE work on the PIPELINE-PARALLEL lane? (the reviewer verified TP only)
# PP 23/17, 2x3090. A1 fresh dir: 5 replies (4 cut at max_tokens=48, 1 natural), the file counted before and after
# the stop. A2 same dir: the load line, the first prompt again, its lkstats window. B fresh dir: cold control (0/0).
# replies.txt is written by rotate() at a CLEAN shutdown only (server/app.py:516,:6341; server/corpus_store.py:68), so
# a mid-run wc -l reads 0 by construction: read the file after docker stop, never after docker rm -f (SIGKILL).
# Usage: bash bench/w64/corpus_pp.sh   [IMG=qengine:w64-ks32 PORT=18118 GPUS=0,1 READY_S=420]
set -u

IMG=${IMG:-qengine:w64-ks32}
PORT=${PORT:-18118}
URL=http://127.0.0.1:$PORT
GPUS=${GPUS:-0,1}
MODELS=${MODELS:-$HOME/Projects/homelab/ai/models}
CACHE=${CACHE:-$HOME/Projects/homelab/ai/broker/var/qengine-cache}
MODEL_DIR=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212
WORK=/tmp/qe-corpus
WARM=$WORK/cpp_a
COLD=$WORK/cpp_b
MAXTOK=${MAXTOK:-48}
NATTOK=${NATTOK:-400}
READY_S=${READY_S:-420}
A1=qe-w64-cpp_a1
A2=qe-w64-cpp_a2
B=qe-w64-cpp_b
PP=(FLASH_PAR=pp FLASH_PP_LAYERS=23,17 FLASH_MAX_SEQS=4 FLASH_BATCH_K1_N=0 FLASH_MTP_K=2
    FLASH_KV_ARCHIVE_GB=10 FLASH_PREFIX_GB=0.5)
LK=(FLASH_PP_LOOKUP=1 FLASH_CORPUS=33554432 FLASH_BLK_HI=12 FLASH_BLK_LMAX=16 FLASH_LK_STATS=1
    FLASH_LK_STATS_EVERY=8 QE_CORPUS_FILE=/corpus/replies.txt)
SRV=(--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0)
P1='In one short paragraph, name three sorting algorithms and the worst-case cost of each.'

say() { printf '%s\n' "$*"; }
cleanup() { local c; for c in $A1 $A2 $B; do docker rm -f "$c" >/dev/null 2>&1; done; }
trap cleanup EXIT INT TERM
lines() { if [ -f "$1" ]; then wc -l < "$1" | tr -d ' '; else echo 0; fi; }
lkmark() { docker logs "$1" 2>&1 | grep -ac '\[lkstats\]'; }
lksum() { awk '{for(i=1;i<=NF;i++){if($i~/^offered=/){split($i,a,"=");o+=a[2]} else if($i~/^accepted=/){split($i,a,"=");p+=a[2]}}} END{printf "%d/%d", o+0, p+0}' "$1"; }

serve() {  # serve NAME CORPUS_DIR
  local c=$1 d=$2 e t0 st
  local -a cmd=(docker run -d --name "$c" --gpus "device=$GPUS" --ipc host --ulimit memlock=-1
    --security-opt label=disable -p "$PORT:8080" -v "$MODELS:/app/models:ro"
    -v "$CACHE:/root/.cache/qengine" -v "$d:/corpus" -e "QE_MODEL=$MODEL_DIR")
  for e in "${PP[@]}" "${LK[@]}"; do cmd+=(-e "$e"); done
  cmd+=("$IMG" "${SRV[@]}")
  docker rm -f "$c" >/dev/null 2>&1
  say "  start $c  corpus=$d  image=$IMG  port=$PORT"
  "${cmd[@]}" >/dev/null || { say "  docker run failed"; return 1; }
  t0=$SECONDS
  while [ $((SECONDS - t0)) -lt "$READY_S" ]; do
    st=$(docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null || echo gone)
    [ "$st" = true ] || { say "  $c stopped early; last log:"; docker logs --tail 15 "$c" 2>&1 | sed 's/^/    /'; return 1; }
    curl -sf -m 5 "$URL/v1/models" >/dev/null 2>&1 && return 0
    sleep 3
  done
  say "  timeout: $URL/v1/models did not answer in ${READY_S}s"; return 1
}

send() {  # send NAME TAG MAXTOK PROMPT
  local m0 rc body lk=$WORK/$2.lk
  m0=$(lkmark "$1")
  body=$(printf '{"model":"qwen4-35b-a3b-qengine","messages":[{"role":"user","content":"%s"}],"max_tokens":%s,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' "$4" "$3")
  rc=$(curl -s -m 1200 -o "$WORK/$2.json" -w '%{http_code}' -H 'Content-Type: application/json' -d "$body" "$URL/v1/chat/completions")
  sleep 1; docker logs "$1" 2>&1 | grep -a '\[lkstats\]' | tail -n +"$((m0 + 1))" > "$lk"
  printf '    %-7s http=%s  %s lkstats line(s)  offered/accepted=%s\n' "$2" "${rc:-curl-fail}" "$(wc -l < "$lk" | tr -d ' ')" "$(lksum "$lk")"
  [ "${rc:-x}" = 200 ] || { say "  request $2 failed: $WORK/$2.json"; return 1; }
}

say "corpus file on the PP lane - PP 23/17, 2x3090, image $IMG, port $PORT"
say "env: ${PP[*]} ${LK[*]}"
[ -d "$MODELS" ] && [ -d "$CACHE" ] || { say "missing MODELS or CACHE"; exit 2; }
curl -sf -m 2 "$URL/v1/models" >/dev/null 2>&1 && { say "port $PORT already answers: another arm runs"; exit 2; }
mkdir -p "$WORK"

say "A1 - fresh dir $WARM: 5 replies (4 x max_tokens=$MAXTOK, 1 natural), then docker stop"
rm -rf "$WARM"; mkdir -p "$WARM"
serve "$A1" "$WARM" || exit 2
docker logs "$A1" 2>&1 | grep -aE 'parallel mode: pp|\[corpus-file\]' | sed 's/^/    /' | head -4
send "$A1" a1_p1 "$MAXTOK" "$P1" || exit 2
send "$A1" a1_p2 "$MAXTOK" 'In one short paragraph, say what a mutex protects and give one example.' || exit 2
send "$A1" a1_p3 "$MAXTOK" 'In one short paragraph, explain the difference between a process and a thread.' || exit 2
send "$A1" a1_p4 "$MAXTOK" 'In one short paragraph, list three ways to avoid a deadlock in threads.' || exit 2
send "$A1" a1_p5 "$NATTOK" 'In one sentence, say what a hash table is and what it is used for.' || exit 2
BEFORE=$(lines "$WARM/replies.txt")
say "  lines BEFORE the stop: replies.txt=$BEFORE (expect 0: rotate() has not run; the .cur generation is not the file)"
docker stop -t 30 "$A1" >/dev/null 2>&1
sleep 5
AFTER=$(lines "$WARM/replies.txt")
say "  lines AFTER docker stop + 5s: replies.txt=$AFTER (expect 5)"
docker logs "$A1" 2>&1 | grep -a '\[corpus-file\]' | sed 's/^/    /'

say "A2 - restart on the SAME dir $WARM: the load line, then the first prompt again"
serve "$A2" "$WARM" || exit 2
LOADED=$(docker logs "$A2" 2>&1 | sed -n 's/.*\[corpus-file\] loaded \([0-9][0-9]*\) answers.*/\1/p' | tail -1)
say "  [corpus-file] loaded on restart: ${LOADED:-<no line>} answers (expect 5)"
send "$A2" a2_p1 "$MAXTOK" "$P1" || exit 2
docker logs "$A2" 2>&1 | grep -a '\[lkstats\]' | tail -2 | sed 's/^/    /'

say "B - cold control, fresh dir $COLD, same image and env"
rm -rf "$COLD"; mkdir -p "$COLD"
serve "$B" "$COLD" || exit 2
LOADEDB=$(docker logs "$B" 2>&1 | sed -n 's/.*\[corpus-file\] loaded \([0-9][0-9]*\) answers.*/\1/p' | tail -1)
say "  [corpus-file] loaded: ${LOADEDB:-<no line>} answers (expect 0)"
send "$B" b_p1 "$MAXTOK" "$P1" || exit 2
docker logs "$B" 2>&1 | grep -a '\[lkstats\]' | tail -2 | sed 's/^/    /'

printf '%-24s %-16s %-16s %-8s %s\n' "arm" "lines before stop" "lines after stop" "loaded" "lookup offered/accepted"
printf '%-24s %-16s %-16s %-8s %s\n' "A1 PP fresh, 5 replies" "$BEFORE" "$AFTER" "-" "-"
printf '%-24s %-16s %-16s %-8s %s\n' "A2 PP restart, same dir" "-" "-" "${LOADED:-?}" "$(lksum "$WORK/a2_p1.lk")"
printf '%-24s %-16s %-16s %-8s %s\n' "B  cold, fresh dir" "-" "-" "${LOADEDB:-?}" "$(lksum "$WORK/b_p1.lk")"

say "flush boundary: replies.txt gets its lines from rotate() at a clean shutdown only, so wc -l right after the"
say "  traffic is 0 by construction; read it after docker stop (SIGTERM -> handle_exit -> _corpus_flush(True) ->"
say "  rotate), never after docker rm -f. Expected: 0 before, 5 after, 5 loaded, A2 offered/accepted > 0, B 0/0;"
say "  A2 = 0/0 too means the recovery does not reach the lookup on the PP lane. Artifacts: $WORK (json, lk, logs)."
say "CORPUS_PP_DONE"
