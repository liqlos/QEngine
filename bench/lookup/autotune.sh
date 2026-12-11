#!/bin/bash
set -euo pipefail
: "${LK_DB:?path to the opencode.db to replay}"
: "${LK_TOKENIZER:?path to tokenizer.json of the served model}"
: "${LK_WORK:?work directory (bins, counters, state, proposal)}"
LK_MODEL="${LK_MODEL:-qwen4-35b-a3b-qengine}"
LK_PYTHON="${LK_PYTHON:-python3}"
LK_HOURS="${LK_HOURS:-24}"
LK_NRUN="${LK_NRUN:-5}"
LK_COST="${LK_COST:-0.04}"
LK_CUR="${LK_CUR:-hi=12,lmax=8,mmin=8,cmin=12,win=1}"
LK_MARGIN="${LK_MARGIN:-1.5}"
LK_NIGHTS="${LK_NIGHTS:-2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$LK_WORK/bins"
if [ ! -x "$LK_WORK/lk_tune" ] || [ "$HERE/lk_tune.cpp" -nt "$LK_WORK/lk_tune" ] || [ "$ROOT/src/lk_shadow.h" -nt "$LK_WORK/lk_tune" ]; then
  g++ -std=c++17 -O2 -I"$ROOT/src" "$HERE/lk_tune.cpp" -o "$LK_WORK/lk_tune" -pthread
fi
"$LK_PYTHON" "$HERE/extract.py" --db "$LK_DB" --model "$LK_MODEL" --out "$LK_WORK/sessions.jsonl"
"$LK_PYTHON" "$HERE/build_bins.py" --sessions "$LK_WORK/sessions.jsonl" --tokenizer "$LK_TOKENIZER" --out "$LK_WORK/bins"
"$LK_WORK/lk_tune" replay --dir="$LK_WORK/bins" --hours="$LK_HOURS" --rec-step=1 --nrun="$LK_NRUN" --out="$LK_WORK/counters-$(date +%F).txt"
"$LK_WORK/lk_tune" tune --in="$LK_WORK/counters-$(date +%F).txt" --cost="$LK_COST" --cur="$LK_CUR" --margin="$LK_MARGIN" --nights="$LK_NIGHTS" \
  --state="$LK_WORK/state.txt" --env-out="$LK_WORK/proposal.env" | tee "$LK_WORK/report-$(date +%F).txt"
rm -f "$LK_WORK/sessions.jsonl"
