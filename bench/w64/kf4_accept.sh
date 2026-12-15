#!/bin/bash
# 2026-12-15: the INT6 checkpoint was deleted from the disk on the owner's order (51 GB freed); the
# INT6 side of this campaign needs a re-download first (see docs/KF4-ACCEPT-AB.md).
# KF4 vs INT6 acceptance A/B: the acceptance length the 07:21-08:03 campaign never measured, plus
# speed, parity and goodput on the same benches. Writes bench/w64/results/<prefix><rep>_<arm>.*
set -u
REPO=/home/aleksei/Projects/homelab/ai/qengine
BENCH=$REPO/bench/w64
IMG=${IMG:-qengine:w64-r20}
R=${R:-3}
TOK=${TOK:-300}
TASKS=${TASKS:-0}
SEED=${SEED:-424242}
SLOTS=${SLOTS:-6}
PORT0=${PORT0:-18160}
METRICS_PORT=${METRICS_PORT:-9393}
PREFIX=${PREFIX:-kfa_}
ORDER_SEED=${ORDER_SEED:-20261214}
COOLDOWN=${COOLDOWN:-12}
FRESH_S=${FRESH_S:-120}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
export ALLOW_INCOMPLETE
OUT=${OUT:-/tmp/kfa}
RES=${RES:-$BENCH/results}
MODELS=${MODELS:-$HOME/Projects/homelab/ai/models}
KF4=${KF4:-/app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207}
INT6=${INT6:-/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212}
mkdir -p "$OUT" "$RES"

[ "$R" -ge 2 ] || { echo "R=$R: a CI over one run is not a measurement, set R>=2"; exit 2; }
[ "$TOK" -ge 64 ] || { echo "TOK=$TOK: too few tokens for a stable acceptance length"; exit 2; }

host_of() {
  case "$1" in
    /app/models/*) echo "$MODELS/${1#/app/models/}" ;;
    *) echo "$1" ;;
  esac
}

preflight() {
  local bad=0
  python3 - "$(host_of "$INT6")" "$(host_of "$KF4")" "$FRESH_S" <<'PY' || bad=1
import glob, json, os, sys, time
fresh = float(sys.argv[3])
allow = os.environ.get("ALLOW_INCOMPLETE") == "1"
bad = 0
for d in sys.argv[1:3]:
    if not os.path.isdir(d):
        print("preflight: FAIL no such checkpoint directory: %s" % d)
        bad = 1
        continue
    files = [os.path.join(d, f) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]
    files_safetensors = [f for f in files if f.endswith(".safetensors")]
    shards = sorted(glob.glob(os.path.join(d, "experts-*.safetensors")))
    idx = []
    for s in shards:
        try:
            idx.append(int(os.path.basename(s).split("-")[1].split(".")[0]))
        except (IndexError, ValueError):
            idx.append(-1)
    if not files_safetensors:
        print("preflight: FAIL no *.safetensors at all in %s" % d)
        bad = 1
        continue
    if shards and sorted(idx) != list(range(len(idx))):
        print("preflight: FAIL shards are not contiguous 0..%d in %s (got %s)"
              % (len(idx) - 1, d, sorted(idx)))
        bad = 1
    small = [os.path.basename(s) for s in shards if os.path.getsize(s) < 100000000]
    if small:
        print("preflight: FAIL shard(s) under 100 MB, a truncated copy? %s" % ", ".join(small[:4]))
        bad = 1
    for need in ("base.safetensors", "config.json"):
        if not os.path.exists(os.path.join(d, need)):
            print("preflight: FAIL %s is missing %s" % (d, need))
            bad = 1
    if not glob.glob(os.path.join(d, "*.index.json")):
        print("preflight: FAIL %s has no model.safetensors.index.json: the copy is incomplete "
              "or not a QEngine checkpoint" % d)
        bad = 1
    for index_json in glob.glob(os.path.join(d, "*.index.json")):
        try:
            weight_map = json.load(open(index_json)).get("weight_map") or {}
        except Exception as ex:
            print("preflight: FAIL cannot read %s (%r)" % (index_json, ex))
            bad = 1
            continue
        missing = sorted({f for f in weight_map.values()
                          if not os.path.exists(os.path.join(d, f))})
        if missing:
            print("preflight: FAIL %s lists %d missing file(s): %s"
                  % (os.path.basename(index_json), len(missing), ", ".join(missing[:4])))
            bad = 1
        empty = sorted({f for f in weight_map.values()
                        if os.path.exists(os.path.join(d, f))
                        and os.path.getsize(os.path.join(d, f)) == 0})
        if empty:
            print("preflight: FAIL %s lists %d empty file(s): %s"
                  % (os.path.basename(index_json), len(empty), ", ".join(empty[:4])))
            bad = 1
    newest = max((os.path.getmtime(f) for f in files), default=0.0)
    age = time.time() - newest
    total = sum(os.path.getsize(f) for f in files)
    print("preflight: %-52s %6.1f GiB  %2d experts  %2d files  newest %.0f s ago"
          % (os.path.basename(d)[:52], total / 2 ** 30, len(shards), len(files_safetensors),
             age))
    if age < fresh:
        print("preflight: FAIL %s was written %.0f s ago: an upload or a convert is still running "
              "(FRESH_S=%d, wait and rerun)" % (os.path.basename(d), age, fresh))
        bad = 1
if bad and allow:
    print("preflight: OVERRIDDEN by ALLOW_INCOMPLETE=1, the run is not comparable to a clean one")
    sys.exit(0)
sys.exit(1 if bad else 0)
PY
  docker image inspect "$IMG" >/dev/null 2>&1 || { echo "preflight: FAIL image $IMG is not local"; bad=1; }
  if docker ps --format '{{.Names}} {{.Image}}' 2>/dev/null | grep -q 'qengine:'; then
    echo "preflight: WARNING a qengine container is already up, it may hold GPU memory:"
    docker ps --format '  {{.Names}}  {{.Image}}  {{.Status}}' | grep 'qengine:' | grep -v '  qe-w64-'
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qE '^qe-w64-'; then
    echo "preflight: FAIL another qe-w64-* container is running, this window is exclusive:"
    docker ps --format '  {{.Names}}  {{.Status}}' | grep -E '^  qe-w64-'
    bad=1
  fi
  local p
  for p in $(seq $((PORT0 + 1)) $((PORT0 + 2 * R))); do
    if ss -ltn 2>/dev/null | awk 'NR > 1 {print $4}' | grep -q ":$p$"; then
      echo "preflight: FAIL port $p is already listening"
      bad=1
    fi
  done
  return $bad
}

preflight || { echo "PREFLIGHT FAILED, nothing was started"; exit 1; }

ORDER=$(python3 -c "import random, sys; random.seed(int(sys.argv[1])); a = ['int6'] * int(sys.argv[2]) + ['kf4'] * int(sys.argv[2]); random.shuffle(a); print(' '.join(a))" "$ORDER_SEED" "$R")
echo "order: $ORDER"

B=(--env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=6 --env FLASH_BATCH_K1_N=0 --env FLASH_MTP_K=2 --env FLASH_KV_ARCHIVE_GB=10 --env FLASH_PREFIX_GB=0.5)
L=(--env FLASH_PP_LOOKUP=1 --env FLASH_CORPUS=33554432 --env FLASH_CORPUS_MIN=8 --env FLASH_CORPUS_SCAN=8388608 --env QE_CORPUS_FILE=/corpus/replies.txt --env FLASH_LK_STATS=1 --env FLASH_BLK_HI=12 --env FLASH_BLK_Q=1 --env FLASH_BLK_LMAX=16)

python3 - "$RES/${PREFIX}manifest.json" "$PREFIX" "$IMG" "$R" "$TOK" "$TASKS" "$SEED" "$ORDER" "$PORT0" "$FRESH_S" "${B[*]}" "${L[*]}" "$INT6" "$KF4" <<'PY'
import json, sys, time
keys = ("path", "prefix", "image", "R", "TOK", "TASKS", "SEED", "order", "PORT0",
        "FRESH_S", "env_b", "env_l", "int6", "kf4")
rec = dict(zip(keys, sys.argv[1:]))
rec["stamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
rec["order"] = rec["order"].split()
for key in ("R", "TOK", "TASKS", "SEED", "PORT0", "FRESH_S"):
    rec[key] = int(rec[key])
path = rec.pop("path")
json.dump(rec, open(path, "w"), indent=1)
print("manifest: %s" % path)
PY

REF=""
n_int6=0
n_kf4=0
i=0
for arm in $ORDER; do
  i=$((i + 1))
  case $arm in
    int6) n_int6=$((n_int6 + 1)); rep=$n_int6 ;;
    kf4) n_kf4=$((n_kf4 + 1)); rep=$n_kf4 ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  nm=${PREFIX}${rep}_${arm}
  port=$((PORT0 + i))
  cdir=/tmp/qe-corpus/$nm
  echo "=== run $i arm $arm rep $rep port $port ($(date +%H:%M:%S))"
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  rm -rf "$cdir"; mkdir -p "$cdir"
  case $arm in
    int6) E=(--env QE_MODEL=$INT6) ;;
    kf4) E=(--env QE_MODEL=$KF4) ;;
  esac
  python3 "$BENCH/ab.py" --name "$nm" --image "$IMG" --corpus "$cdir" --port "$port" --out "$RES" \
    --temperature 0 --keep --scenarios edit,repeat --conc 1,4 --reqs 2 --max-tokens "$TOK" \
    --args '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0' "${B[@]}" "${L[@]}" "${E[@]}" 2>&1 \
    | grep -aE '^(edit|repeat) |NOT READY'
  if ! python3 - "$RES/$nm.json" <<'PY'
import json, sys
try:
    rec = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
sys.exit(0 if rec.get("ready") else 1)
PY
  then
    echo "run $nm did not become ready, stopping the campaign (see $RES/$nm.json)"
    docker rm -f "qe-w64-$nm" >/dev/null 2>&1
    rm -rf "$cdir"
    exit 1
  fi
  # /api/stats lives on the metrics port inside the container (9393), not on the API port ab.py
  # publishes (8080): reach it over the bridge address, the container is kept until after the collect
  IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "qe-w64-$nm" 2>/dev/null)
  if [ -n "$IP" ]; then
    echo "  stats: http://$IP:$METRICS_PORT/api/stats"
    python3 "$BENCH/kf4_accept.py" --collect --name "$nm" --dir "$RES" --port "$port" \
        --stats-url "http://$IP:$METRICS_PORT/api/stats" --ref "${REF}"
  else
    echo "  stats: no container IP, the tokens/step cross-check stays empty"
    python3 "$BENCH/kf4_accept.py" --collect --name "$nm" --dir "$RES" --port "$port" --ref "${REF}"
  fi
  if [ "$arm" = int6 ] && [ -z "$REF" ]; then
    REF=$nm
    echo "reference run for parity: $REF"
  fi
  if [ "$TASKS" -gt 0 ]; then
    python3 "$REPO/bench/agentload.py" --url "http://127.0.0.1:$port" --slots "$SLOTS" --tasks "$TASKS" \
      --turns 3 --max-tokens 200 --token-len 6000 --warm 2 --seeds "$SEED" \
      --out "$RES/$nm.agentload.json" 2>&1 | grep -aE 'solved:|tasks/hour|check pass'
  fi
  docker rm -f "qe-w64-$nm" >/dev/null 2>&1
  rm -rf "$cdir"
  sleep "$COOLDOWN"
done

echo "=== parity against $REF"
python3 "$BENCH/kf4_accept.py" --refresh-parity --dir "$RES" --prefix "$PREFIX" --ref "$REF"
echo "=== summary"
python3 "$BENCH/kf4_accept.py" --dir "$RES" --prefix "$PREFIX" --json "$OUT/summary.json" --verbose
rc=$?
echo "KFA_DONE rc=$rc"
exit $rc
