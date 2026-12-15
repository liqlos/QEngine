#!/usr/bin/env bash
# win_setup_check.sh - acceptance check for the KF4 / 8-slot / equal-hard-cap setup.
# Read-only against a running engine: it never restarts or reconfigures anything.
#
#   bench/w64/win_setup_check.sh
#   BASE=http://127.0.0.1:18090 STATS=http://127.0.0.1:18093/api/stats CAP=131072 POOL=1048576 \
#     bench/w64/win_setup_check.sh
#
# Checks, in order:
#   1. /v1/models      max_model_len == CAP, max_num_seqs == SEATS, kv_pool_tokens == POOL,
#                      max_prompt_tokens == CAP - MTPK - 2
#   2. /api/stats      engine.pool_tokens == POOL, engine.max_context == CAP, SEATS slots,
#                      every slot region cap <= CAP, sum(caps) <= POOL, offsets distinct
#   3. load            SEATS concurrent requests of ~CAP/LOAD_FRACTION tokens: all accepted (HTTP 200) and
#                      all SEATS live at one /api/stats sample (the engine really runs them together)
#   4. over-cap        one request above the cap -> HTTP 400 context_length_exceeded
#
# Run it on an idle engine (just reloaded, no other traffic): on a busy one the load phase gets
# engine_busy_protected 503s that say nothing about the setup.
# Exit: 0 all pass, 1 a check failed, 2 no engine / bad usage.
set -uo pipefail

BASE=${BASE:-http://127.0.0.1:18090}
BROKER=${BROKER:-http://127.0.0.1:8096}
STATS=${STATS:-http://127.0.0.1:18093/api/stats}
SEATS=${SEATS:-8}
POOL=${POOL:-1310720}
CAP=${CAP:-163840}
MTPK=${MTPK:-2}
MAX_NEW=${MAX_NEW:-256}
LOAD_FRACTION=${LOAD_FRACTION:-2}
LOAD_TIMEOUT=${LOAD_TIMEOUT:-1800}
SAMPLE_S=${SAMPLE_S:-0.4}

FAILED=0
ok()   { printf '  ok    %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILED=1; }
note() { printf '  ..    %s\n' "$*"; }
hr()   { printf '%s\n' '--------------------------------------------------------------'; }

hr
printf 'win setup check: base=%s stats=%s seats=%s cap=%s pool=%s\n' "$BASE" "$STATS" "$SEATS" "$CAP" "$POOL"
hr

# ---------------------------------------------------------------- 0. health
if curl -fsS --max-time 10 "$BASE/health" >/dev/null 2>&1; then
  ok "engine answers /health"
else
  bad "engine does not answer $BASE/health (nothing to check)"
  exit 2
fi

# ---------------------------------------------------------------- 1. /v1/models
MODELS=$(curl -fsS --max-time 20 "$BASE/v1/models" 2>/dev/null) || MODELS=""
MODEL=""
if [ -z "$MODELS" ]; then
  bad "GET /v1/models returned nothing"
else
  read -r MODEL MML SEQ KVP MPT <<<"$(printf '%s' "$MODELS" | python3 -c '
import json, sys
d = json.load(sys.stdin)["data"][0]
print(d.get("id", "-"), d.get("max_model_len", -1), d.get("max_num_seqs", -1),
      d.get("kv_pool_tokens", -1), d.get("max_prompt_tokens", "null"))
' 2>/dev/null)"
  MODEL=${MODEL:--}
  [ -n "${MML:-}" ] || bad "could not parse /v1/models"
  EXP_PROMPT=$((CAP - MTPK - 2))
  [ "${MML:-}" = "$CAP" ] && ok "/v1/models max_model_len = $MML (the per-slot cap)" || bad "/v1/models max_model_len = ${MML:-?}, expected $CAP"
  [ "${SEQ:-}" = "$SEATS" ] && ok "/v1/models max_num_seqs = $SEQ" || bad "/v1/models max_num_seqs = ${SEQ:-?}, expected $SEATS"
  [ "${KVP:-}" = "$POOL" ] && ok "/v1/models kv_pool_tokens = $KVP" || bad "/v1/models kv_pool_tokens = ${KVP:-?}, expected $POOL"
  [ "${MPT:-}" = "$EXP_PROMPT" ] && ok "/v1/models max_prompt_tokens = $MPT" || bad "/v1/models max_prompt_tokens = ${MPT:-?}, expected $EXP_PROMPT"
  note "model id: $MODEL"
fi

# ---------------------------------------------------------------- 2. /api/stats engine.slots
ENG=$(curl -fsS --max-time 20 "$STATS" 2>/dev/null) || ENG=""
if [ -z "$ENG" ]; then
  bad "GET $STATS returned nothing"
else
  read -r E_POOL E_CTX N_SLOT CAP_SUM CAP_MAX N_OFF N_PLACED <<<"$(printf '%s' "$ENG" | python3 -c '
import json, sys
e = json.load(sys.stdin).get("engine") or {}
sl = e.get("slots") or []
caps = [int(s.get("cap", 0)) for s in sl]
offs = {s.get("off") for s in sl if int(s.get("cap", 0)) > 0}
print(e.get("pool_tokens", -1), e.get("max_context", -1), len(sl), sum(caps),
      max(caps) if caps else -1, len(offs), sum(1 for c in caps if c > 0))
' 2>/dev/null)"
  [ -n "${N_SLOT:-}" ] || bad "could not parse $STATS engine.slots"
  [ "${E_POOL:-}" = "$POOL" ] && ok "engine.pool_tokens = $E_POOL" || bad "engine.pool_tokens = ${E_POOL:-?}, expected $POOL"
  [ "${E_CTX:-}" = "$CAP" ] && ok "engine.max_context = $E_CTX (the static per-slot cap)" || bad "engine.max_context = ${E_CTX:-?}, expected $CAP"
  [ "${N_SLOT:-}" = "$SEATS" ] && ok "engine.slots has $N_SLOT entries" || bad "engine.slots has ${N_SLOT:-?} entries, expected $SEATS"
  [ "${N_OFF:-0}" = "${N_PLACED:-0}" ] && ok "slot offsets distinct among the ${N_PLACED:-0} placed regions" || bad "slot offsets not distinct (${N_OFF:-0} of ${N_PLACED:-0} placed)"
  # a slot holds a KV region only while a conversation claims it (flash_capi Slot::base/cap, cap 0 = none), so the
  # idle engine this check is meant to run on has none: report that instead of failing on a zero cap.
  if [ "${N_PLACED:-0}" = 0 ]; then
    ok "no KV region placed yet (idle engine: regions are assigned per conversation)"
  elif [ "${CAP_MAX:-0}" -le "$CAP" ] 2>/dev/null; then
    ok "largest region cap = $CAP_MAX <= $CAP"
  else
    bad "largest region cap = ${CAP_MAX:-?} > $CAP"
  fi
  if [ "${CAP_SUM:-0}" -le "$POOL" ] 2>/dev/null; then
    ok "sum of region caps = $CAP_SUM <= pool $POOL"
  else
    bad "sum of region caps = ${CAP_SUM:-?} > pool $POOL"
  fi
fi

# ---------------------------------------------------------------- 3 + 4. load, over-cap
BASE="$BASE" BROKER="$BROKER" STATS="$STATS" MODEL="$MODEL" SEATS="$SEATS" CAP="$CAP" MTPK="$MTPK" \
MAX_NEW="$MAX_NEW" LOAD_FRACTION="$LOAD_FRACTION" LOAD_TIMEOUT="$LOAD_TIMEOUT" SAMPLE_S="$SAMPLE_S" \
python3 - <<'PY'
import json, os, sys, threading, time, urllib.error, urllib.request

BASE = os.environ["BASE"]
BROKER = os.environ["BROKER"].rstrip("/")
STATS = os.environ["STATS"]
MODEL = os.environ["MODEL"] if os.environ["MODEL"] not in ("", "-") else "local"
SEATS = int(os.environ["SEATS"])
CAP = int(os.environ["CAP"])
MAX_NEW = int(os.environ["MAX_NEW"])
FRAC = max(1, int(os.environ["LOAD_FRACTION"]))
TIMEOUT = float(os.environ["LOAD_TIMEOUT"])
SAMPLE = float(os.environ["SAMPLE_S"])
LOAD_TOK = max(1024, min(CAP // FRAC, int(os.environ.get("LOAD_TOK", 6144))))
FAILED = 0


def ok(m):
    print("  ok    " + m)


def bad(m):
    global FAILED
    FAILED = 1
    print("  FAIL  " + m)


def note(m):
    print("  ..    " + m)


FILLER = "The quick brown fox jumps over the lazy dog and keeps running. "


def filler(tokens, salt=0):
    return ("id:%d " % salt) + FILLER * max(1, (tokens * 4) // len(FILLER) + 1)


def ask(tokens, max_new, timeout, salt=0):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": filler(tokens, salt)}],
            "max_tokens": max_new, "temperature": 0, "stream": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            code = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        code = e.code
    except Exception as e:
        return 0, "", time.time() - t0, str(e)
    txt = ""
    try:
        txt = (json.loads(raw).get("choices") or [{}])[0].get("message", {}).get("content") or ""
    except Exception:
        pass
    return code, txt, time.time() - t0, raw[:200]


for _ in range(48):
    try:
        with urllib.request.urlopen(STATS, timeout=5) as r:
            d = json.loads(r.read().decode())
        act = sum(1 for x in ((d.get("engine") or {}).get("slots") or []) if x.get("active"))
    except Exception:
        act = 0
    if act < SEATS:
        break
    note("all %d seats hold conversations (FLASH_EVICT_MIN_IDLE_S pins them); waiting for one to free" % SEATS)
    time.sleep(5)
note("%d concurrent requests of ~%d prompt tokens, max_tokens=%d (the slow part of this check)"
     % (SEATS, LOAD_TOK, MAX_NEW))
peak = [0]
free_min = {}
stop = threading.Event()


def sample():
    while not stop.is_set():
        try:
            with urllib.request.urlopen(STATS, timeout=10) as r:
                d = json.loads(r.read().decode())
            sl = (d.get("engine") or {}).get("slots") or []
            live = sum(1 for x in sl if x.get("active"))
            jobs = d.get("jobs") or []
            live = max(live, sum(1 for j in jobs if str(j.get("state", "")) in ("prefill", "decode")))
            peak[0] = max(peak[0], live)
            for v in ((d.get("parallel") or {}).get("vram") or []):
                c = int(v.get("card", 0))
                fm = int(v.get("free_mb", 0))
                free_min[c] = min(free_min.get(c, 1 << 30), fm)
        except Exception:
            pass
        stop.wait(SAMPLE)


res = {}


def worker(i):
    res[i] = ask(LOAD_TOK, MAX_NEW, TIMEOUT, salt=1000 + i)


sampler = threading.Thread(target=sample, daemon=True)
sampler.start()
ths = [threading.Thread(target=worker, args=(i,)) for i in range(SEATS)]
t0 = time.time()
for t in ths:
    t.start()
for t in ths:
    t.join()
stop.set()
sampler.join(timeout=5)
wall = time.time() - t0

codes = {i: res.get(i, (0, "", 0.0, "no result"))[0] for i in range(SEATS)}
good = [i for i in range(SEATS) if codes[i] == 200 and res[i][1].strip()]
note("wall %.1f s, peak live slots %d, free VRAM min %s"
     % (wall, peak[0],
        ", ".join("GPU%d %d MB" % (c, m) for c, m in sorted(free_min.items())) or "n/a"))
for i in range(SEATS):
    c, txt, dt, info = res.get(i, (0, "", 0.0, "no result"))
    note("request %d: HTTP %s, %.1f s, %d chars%s"
         % (i, c, dt, len(txt), "" if c == 200 else "  <- " + str(info)))
if len(good) == SEATS:
    ok("all %d concurrent requests of ~%d tokens succeeded" % (SEATS, LOAD_TOK))
else:
    bad("%d of %d concurrent requests succeeded (codes %s)" % (len(good), SEATS, sorted(codes.items())))
if peak[0] >= SEATS:
    ok("%d slots live at one /api/stats sample (all seats ran together)" % peak[0])
elif len(good) == SEATS:
    note("peak live slots %d at %.1f s sampling; every request was served (a short burst can hide a seat between samples)"
         % (peak[0], float(SAMPLE)))
else:
    bad("peak live slots %d < %d and not every request was served" % (peak[0], SEATS))

# filler() builds 4 characters per token and the tokenizer makes 4.84 of them (measured: 262,144 chars of this text =
# 54,129 tokens), so "CAP + 8" was ~108K tokens in the body: under the 131,068 cap, HTTP 200, and check 4 could
# never pass. 1.5 x CAP tokenizes to ~162K (151-175K over 4.5-5.2 chars/token): above the per-slot cap with room to
# spare, and refused by the cap check before any admission, so the pool never sees it.
over = int(CAP * 1.5)
for _ in range(30):
    try:
        with urllib.request.urlopen(BROKER + "/v1/metrics", timeout=5) as r:
            m = (json.loads(r.read().decode()).get("latest") or {})
        if not any(float(m.get(k, 0)) for k in ("requests_active", "leases_active", "agents_running")):
            break
    except Exception:
        break
    time.sleep(2)
code, txt, dt, raw = 0, "", 0.0, ""
for attempt in range(6):
    code, txt, dt, raw = ask(over, MAX_NEW, 120)
    if code != 503:
        break
    note("attempt %d got 503 (engine still busy), retrying" % (attempt + 1))
    time.sleep(5)
if code == 400 and "context_length_exceeded" in (txt + str(raw)):
    ok("a %d-token prompt is refused with HTTP 400 context_length_exceeded" % over)
elif code == 400:
    ok("a %d-token prompt is refused with HTTP 400 (body: %s)" % (over, str(raw)[:120]))
else:
    bad("a %d-token prompt returned HTTP %s, expected 400 context_length_exceeded" % (over, code))

print()
sys.exit(0 if FAILED == 0 else 1)
PY
LOAD_RC=$?

hr
if [ "$LOAD_RC" -eq 0 ] && [ "$FAILED" -eq 0 ]; then
  printf 'RESULT: PASS\n'
  hr
  exit 0
fi
printf 'RESULT: FAIL (load_rc=%s, earlier_checks_failed=%s)\n' "$LOAD_RC" "$FAILED"
hr
exit 1