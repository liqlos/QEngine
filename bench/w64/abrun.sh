#!/bin/bash
# abrun.sh - repeated A/B runs of bench/w64/ab.py in a randomized, interleaved order.
#
# WHY: one run per arm is not a measurement. Drift (thermals, other tenants, VRAM
# layout, page cache) is slow and monotone, so an A A B B sequence can align drift
# with the treatment and invent an effect. This runner executes the SAME arm set R
# times as a randomized complete block: every arm runs exactly once per round, and
# the order inside every round is reshuffled from --seed. Every run is a fresh ab.py
# process with its own container, its own empty corpus directory and its own port,
# so the corpus ring, slot state and VRAM layout cannot leak between runs.
# The env after name| is the treatment (may differ between arms); --env is the shared
# baseline and is hard-checked by stats.py (plan.base_env), while the treatment env
# is reported as a treatment delta.
#
# THEN: every result is handed to stats.py, which prints per-arm mean/stdev/SE/95 % CI
# and a Welch t-test + seeded bootstrap CI of each arm against --baseline.
#
# RESULT FILES: results/ab_<run>_<arm>.json (R=1) or
#               results/ab_<run>_<arm>_r<rep>.json (R>1, repeats never overwrite).
# Each JSON keeps ab.py's fields and gains "arm", "run_id", "repeat" and "plan"
# (round, order index, port, corpus, image, scenarios, conc, reqs, max_tokens, warm,
# temperature, args, base_env, arm_env) so stats.py can verify the configs.
#
# usage:
#   bash bench/w64/abrun.sh --image qengine:w64-hc40 --reps 5 --seed 1234 \
#     --scenarios edit,edit2,repeat,fresh --conc 1,4 --reqs 2 --max-tokens 400 \
#     --env FLASH_PAR=pp --env FLASH_PP_LAYERS=23,17 --env FLASH_MAX_SEQS=4 \
#     --arm 'off' --arm 'w16|FLASH_PP_LOOKUP=1|FLASH_BLK_LMAX=16'
#
# Everything after -- is passed to ab.py unchanged (e.g. --mount ...).
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON:-python3}
OUT="$HERE/results"
IMAGE=""
REPS=3
SEED=1234
SCENARIOS="edit,edit2,repeat,fresh"
CONC="1,4"
REQS=2
MAXTOK=256
WARM=1
TEMPERATURE=0.0
GPUS="0,1"
ABARGS="--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0"
PORT=18110
RUN=""
DRY=0
KEEPGOING=0
NO_STATS=0
BASELINE=""
METRIC="per_stream_tok_s"
STAT_SCEN=""
STAT_CONC=""
CUR_NAME=""
declare -a BASE_ENVS=()
declare -a ARM_SPECS=()
declare -a ARM_NAMES=()
declare -a EXTRA=()
ENV_ARGS=()

die() {
    echo "abrun: $*" >&2
    exit 2
}

trim() {
    local text=$1
    text=${text%$'\r'}
    text=${text#"${text%%[![:space:]]*}"}
    text=${text%"${text##*[![:space:]]}"}
    printf '%s' "$text"
}

usage() {
    cat <<'USAGE'
abrun.sh - R repeats of every arm in a randomized, interleaved order, then stats.py.

usage:
  bash bench/w64/abrun.sh --image IMG --arm 'name|ENV=VAL|...' [--arm '...'] [options]

required:
  --image IMG          docker image tag used by every run (e.g. qengine:w64-hc40)
  --arm SPEC           arm: 'name|ENV=VAL|ENV=VAL' (repeatable; >=2 arms to compare).
                       The env after the first '|' is the treatment and may differ
                       between arms. Use --env for the shared baseline.
  --arms-file FILE     read 'name|ENV=...' lines from FILE (blank/# lines ignored)

design:
  --reps R             runs per arm (default 3; a CI needs R>=2)
  --seed N             shuffle seed (default 1234). The order is a randomized
                       complete block: every arm once per round, each round shuffled.
  --env K=V            shared base env for ALL arms (repeatable); stats.py hard-checks it
  --scenarios LIST     ab.py --scenarios (default edit,edit2,repeat,fresh)
  --conc LIST          ab.py --conc (default 1,4)
  --reqs N             ab.py --reqs (default 2)
  --max-tokens N       ab.py --max-tokens (default 256)
  --warm N             ab.py --warm (default 1)
  --temperature X      ab.py --temperature (default 0.0)
  --gpus LIST          ab.py --gpus (default 0,1)
  --ab-args STRING     ab.py --args (default '--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0')

output and stats:
  --run NAME           run id (default: timestamp); files results/ab_<run>_<arm>[_r<N>].json
  --out DIR            result directory (default bench/w64/results)
  --baseline ARM       arm stats.py compares against (default: the first --arm)
  --metric M           stats.py metric (default per_stream_tok_s)
  --stat-scenario S    stats.py --scenario (default: first of --scenarios)
  --stat-conc C        stats.py --conc (default: first of --conc)
  --no-stats           do not call stats.py; print the command instead
  --dry-run            print the plan and exit: no docker, no writes
  --keep-going         keep going after a failed run (the design is then broken and
                       stats.py will refuse the incomplete arm)
  --python PATH        python interpreter (default $PYTHON or python3)
  -- EXTRA...           pass EXTRA... to ab.py unchanged
  -h, --help           show this help

exit codes: 0 ok (runs made; stats.py exit code is propagated)
            2 usage error, missing docker/python, or a failed run
            3/4 stats.py refused the comparison (config mismatch / n<2)
USAGE
}

cleanup() {
    if [ -n "$CUR_NAME" ]; then
        docker rm -f "qe-w64-$CUR_NAME" >/dev/null 2>&1 || true
        CUR_NAME=""
    fi
}

on_signal() {
    cleanup
    trap - EXIT
    echo "abrun: interrupted" >&2
    exit 130
}

trap cleanup EXIT
trap on_signal INT TERM

while [ $# -gt 0 ]; do
    case "$1" in
        --image)        [ $# -ge 2 ] || die "--image needs a value"; IMAGE=$2; shift 2 ;;
        --reps|--runs)  [ $# -ge 2 ] || die "$1 needs a value"; REPS=$2; shift 2 ;;
        --seed)         [ $# -ge 2 ] || die "--seed needs a value"; SEED=$2; shift 2 ;;
        --scenarios)    [ $# -ge 2 ] || die "--scenarios needs a value"; SCENARIOS=$2; shift 2 ;;
        --conc)         [ $# -ge 2 ] || die "--conc needs a value"; CONC=$2; shift 2 ;;
        --reqs)         [ $# -ge 2 ] || die "--reqs needs a value"; REQS=$2; shift 2 ;;
        --max-tokens|--tokens) [ $# -ge 2 ] || die "$1 needs a value"; MAXTOK=$2; shift 2 ;;
        --warm)         [ $# -ge 2 ] || die "--warm needs a value"; WARM=$2; shift 2 ;;
        --temperature)  [ $# -ge 2 ] || die "--temperature needs a value"; TEMPERATURE=$2; shift 2 ;;
        --gpus)         [ $# -ge 2 ] || die "--gpus needs a value"; GPUS=$2; shift 2 ;;
        --ab-args)      [ $# -ge 2 ] || die "--ab-args needs a value"; ABARGS=$2; shift 2 ;;
        --port)         [ $# -ge 2 ] || die "--port needs a value"; PORT=$2; shift 2 ;;
        --run)          [ $# -ge 2 ] || die "--run needs a value"; RUN=$2; shift 2 ;;
        --env)          [ $# -ge 2 ] || die "--env needs a value"; BASE_ENVS+=("$2"); shift 2 ;;
        --arm)          [ $# -ge 2 ] || die "--arm needs a value"; ARM_SPECS+=("$2"); shift 2 ;;
        --arms-file)    [ $# -ge 2 ] || die "--arms-file needs a value"
                        [ -r "$2" ] || die "cannot read --arms-file $2"
                        while IFS= read -r line || [ -n "$line" ]; do
                            line=$(trim "$line")
                            [ -z "$line" ] && continue
                            case "$line" in \#*) continue ;; esac
                            ARM_SPECS+=("$line")
                        done < "$2"
                        shift 2 ;;
        --out)          [ $# -ge 2 ] || die "--out needs a value"; OUT=$2; shift 2 ;;
        --baseline)     [ $# -ge 2 ] || die "--baseline needs a value"; BASELINE=$2; shift 2 ;;
        --metric)       [ $# -ge 2 ] || die "--metric needs a value"; METRIC=$2; shift 2 ;;
        --stat-scenario) [ $# -ge 2 ] || die "--stat-scenario needs a value"; STAT_SCEN=$2; shift 2 ;;
        --stat-conc)    [ $# -ge 2 ] || die "--stat-conc needs a value"; STAT_CONC=$2; shift 2 ;;
        --no-stats)     NO_STATS=1; shift ;;
        --dry-run)      DRY=1; shift ;;
        --keep-going)   KEEPGOING=1; shift ;;
        --python)       [ $# -ge 2 ] || die "--python needs a value"; PY=$2; shift 2 ;;
        -h|--help)      usage; exit 0 ;;
        --)             shift; EXTRA=("$@"); break ;;
        *)              die "unknown option: $1 (try --help)" ;;
    esac
done

[ -n "$IMAGE" ] || die "--image is required (e.g. --image qengine:w64-hc40)"
[ ${#ARM_SPECS[@]} -ge 1 ] || die "give at least one --arm 'name|ENV=VAL|...' (or --arms-file)"
[[ "$REPS" =~ ^[1-9][0-9]*$ ]] || die "--reps must be a positive integer, got '$REPS'"
[[ "$SEED" =~ ^-?[0-9]+$ ]] || die "--seed must be an integer, got '$SEED'"
[[ "$REQS" =~ ^[1-9][0-9]*$ ]] || die "--reqs must be a positive integer, got '$REQS'"
[[ "$MAXTOK" =~ ^[1-9][0-9]*$ ]] || die "--max-tokens must be a positive integer, got '$MAXTOK'"
[[ "$WARM" =~ ^[0-9]+$ ]] || die "--warm must be a non-negative integer, got '$WARM'"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port must be an integer, got '$PORT'"
[ "$PORT" -ge 1024 ] && [ "$PORT" -le 65000 ] || die "--port must be in 1024..65000"
[ -n "$SCENARIOS" ] || die "--scenarios must not be empty"
[ -n "$CONC" ] || die "--conc must not be empty"
[ -x "$PY" ] || command -v "$PY" >/dev/null 2>&1 || die "python interpreter '$PY' not found"
[ -f "$HERE/ab.py" ] || die "bench/w64/ab.py not found next to abrun.sh"
[ "$NO_STATS" -eq 1 ] || [ -f "$HERE/stats.py" ] || die "bench/w64/stats.py not found"
if [ "$DRY" -eq 0 ]; then
    command -v docker >/dev/null 2>&1 || die "docker not found on PATH"
fi

for spec in "${ARM_SPECS[@]}"; do
    name=$(trim "${spec%%|*}")
    [ -n "$name" ] || die "arm spec '$spec' has no name before the first '|'"
    [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "arm name '$name' must match [A-Za-z0-9][A-Za-z0-9_.-]*"
    for seen in ${ARM_NAMES[@]+"${ARM_NAMES[@]}"}; do
        [ "$seen" = "$name" ] && die "duplicate arm name '$name'"
    done
    ARM_NAMES+=("$name")
done
[ ${#ARM_NAMES[@]} -ge 2 ] || echo "abrun: WARN one arm only; stats.py will print descriptive numbers, not a comparison" >&2
[ "$REPS" -ge 2 ] || echo "abrun: WARN --reps $REPS: one run per arm cannot produce a CI; stats.py will refuse n<2" >&2

if [ -z "$RUN" ]; then
    RUN=$(date +%Y%m%d-%H%M%S)
fi
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--run '$RUN' must match [A-Za-z0-9][A-Za-z0-9_.-]* (it is part of file and container names)"

PLAN=$("$PY" - "$SEED" "$REPS" "${ARM_NAMES[@]}" <<'PYPLAN'
import random
import sys

seed = int(sys.argv[1])
reps = int(sys.argv[2])
names = sys.argv[3:]
rng = random.Random(seed)          # one seeded stream: the plan is reproducible
rows = []
index = 0
for round_no in range(1, reps + 1):
    order = list(names)
    rng.shuffle(order)             # randomized complete block: each arm once per round
    for name in order:
        index += 1
        rows.append("%d\t%d\t%s" % (index, round_no, name))
print("\n".join(rows))
PYPLAN
) || die "cannot build the execution plan"

declare -a P_K=()
declare -a P_R=()
declare -a P_ARM=()
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IFS=$'\t' read -r k r arm <<< "$line"
    P_K+=("$k")
    P_R+=("$r")
    P_ARM+=("$arm")
done <<< "$PLAN"

TOTAL=${#P_K[@]}
EXPECTED=$(( REPS * ${#ARM_NAMES[@]} ))
[ "$TOTAL" -eq "$EXPECTED" ] || die "plan has $TOTAL runs, expected $EXPECTED"
[ $(( PORT + 2 * (TOTAL - 1) )) -le 65535 ] || die "--port $PORT leaves no room for $TOTAL runs (need $(( PORT + 2 * (TOTAL - 1) )))"

name_of() {
    local j=$1
    local name="ab_${RUN}_${P_ARM[$j]}"
    if [ "$REPS" -gt 1 ]; then
        name="${name}_r${P_R[$j]}"
    fi
    printf '%s' "$name"
}

port_of() {
    printf '%d' $(( PORT + 2 * $1 ))
}

corpus_of() {
    printf '/tmp/qe-corpus/%s' "$(name_of "$1")"
}

arm_index_of() {
    local wanted=$1 i
    for i in "${!ARM_NAMES[@]}"; do
        if [ "${ARM_NAMES[$i]}" = "$wanted" ]; then
            printf '%d' "$i"
            return 0
        fi
    done
    return 1
}

# Fills ENV_ARGS with the deduped -e list for one arm: base env first, then the arm
# env; an arm entry overrides a base entry with the same KEY (the shadowed base entry
# is dropped explicitly, so what ab.py records is what we intended).
build_env_args() {
    local idx=$1 spec=${ARM_SPECS[$1]} i part key k skip
    local -a parts=()
    local -a arm_list=()
    local -a arm_keys=()
    local -a base_list=()
    ENV_ARGS=()
    IFS='|' read -r -a parts <<< "$spec"
    for (( i = 1; i < ${#parts[@]}; i++ )); do
        part=$(trim "${parts[i]}")
        [ -z "$part" ] && continue
        key=${part%%=*}
        arm_list+=("$part")
        arm_keys+=("$key")
    done
    for part in ${BASE_ENVS[@]+"${BASE_ENVS[@]}"}; do
        part=$(trim "$part")
        [ -z "$part" ] && continue
        key=${part%%=*}
        skip=0
        for k in ${arm_keys[@]+"${arm_keys[@]}"}; do
            if [ "$k" = "$key" ]; then
                skip=1
                break
            fi
        done
        [ "$skip" -eq 0 ] && base_list+=("$part")
    done
    for part in ${base_list[@]+"${base_list[@]}"} ${arm_list[@]+"${arm_list[@]}"}; do
        ENV_ARGS+=(--env "$part")
    done
}

echo "abrun: image=$IMAGE  reps=$REPS  seed=$SEED  run=$RUN"
echo "       scenarios=$SCENARIOS  conc=$CONC  reqs=$REQS  max_tokens=$MAXTOK  warm=$WARM  temperature=$TEMPERATURE"
echo "       base env (shared, hard-checked by stats.py): ${BASE_ENVS[*]:-(none)}"
echo "       arms (the env after '|' is the treatment and may differ):"
for i in "${!ARM_NAMES[@]}"; do
    echo "         ${ARM_NAMES[$i]}  <- ${ARM_SPECS[$i]}"
done
echo
echo "plan: ${#ARM_NAMES[@]} arm(s) x $REPS rep(s) = $TOTAL runs"
echo "execution order: randomized complete blocks (every arm once per round, each"
echo "round reshuffled from seed $SEED, so drift cannot align with an arm):"
printf '  %-4s  %-5s  %-10s  %-6s  %-52s  %s\n' '#' 'round' 'arm' 'port' 'corpus dir' 'result'
for j in "${!P_K[@]}"; do
    printf '  %-4s  %-5s  %-10s  %-6s  %-52s  %s\n' "${P_K[$j]}" "${P_R[$j]}" "${P_ARM[$j]}" "$(port_of "$j")" "$(corpus_of "$j")" "$OUT/$(name_of "$j").json"
done
echo
echo "compact order: $(for j in "${!P_K[@]}"; do printf 'r%s:%s  ' "${P_R[$j]}" "${P_ARM[$j]}"; done)"

stats_scen=${STAT_SCEN:-${SCENARIOS%%,*}}
stats_conc=${STAT_CONC:-${CONC%%,*}}
stats_baseline=${BASELINE:-${ARM_NAMES[0]}}
if [ "$NO_STATS" -eq 1 ]; then
    stats_hint="(skipped: --no-stats)"
else
    stats_hint="$PY $HERE/stats.py $OUT/ab_${RUN}_*.json --metric $METRIC --scenario $stats_scen --conc $stats_conc --baseline $stats_baseline --json $OUT/ab_${RUN}_stats.json"
fi

if [ "$DRY" -eq 1 ]; then
    echo
    echo "effective env per arm (base env + arm env; an arm entry overrides base):"
    for i in "${!ARM_NAMES[@]}"; do
        build_env_args "$i"
        eff=""
        k=0
        for tok in ${ENV_ARGS[@]+"${ENV_ARGS[@]}"}; do
            if [ $(( k % 2 )) -eq 1 ]; then
                eff="$eff $tok"
            fi
            k=$(( k + 1 ))
        done
        echo "    ${ARM_NAMES[$i]}:${eff:-(none)}"
    done
    echo
    echo "dry-run: nothing was executed and nothing was written."
    if [ "$NO_STATS" -eq 0 ]; then
        echo "stats.py would then run:"
        echo "  $stats_hint"
    fi
    exit 0
fi

mkdir -p "$OUT" || die "cannot create $OUT"
echo

fail=0
for j in "${!P_K[@]}"; do
    idx=${P_K[$j]}
    round=${P_R[$j]}
    arm=${P_ARM[$j]}
    name=$(name_of "$j")
    port=$(port_of "$j")
    corpus=$(corpus_of "$j")
    json="$OUT/$name.json"
    log="$OUT/$name.log"
    echo "=== [$idx/$TOTAL] round $round: arm $arm  port $port  $(date +%H:%M:%S)"
    rm -rf "$corpus"
    mkdir -p "$corpus" || die "cannot create corpus dir $corpus"
    ai=$(arm_index_of "$arm") || die "internal: arm '$arm' is not in the arm list"
    build_env_args "$ai"
    cmd=("$PY" "$HERE/ab.py" --name "$name" --image "$IMAGE" --corpus "$corpus"
         --port "$port" --out "$OUT" --scenarios "$SCENARIOS" --conc "$CONC"
         --reqs "$REQS" --max-tokens "$MAXTOK" --warm "$WARM"
         --temperature "$TEMPERATURE" --gpus "$GPUS" --args "$ABARGS")
    if [ ${#ENV_ARGS[@]} -gt 0 ]; then
        cmd+=("${ENV_ARGS[@]}")
    fi
    if [ ${#EXTRA[@]} -gt 0 ]; then
        cmd+=("${EXTRA[@]}")
    fi
    {
        echo "# abrun $(date -Is) run=$RUN round=$round order=$idx arm=$arm port=$port"
        printf '# cmd:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
    } > "$log"
    CUR_NAME="$name"
    "${cmd[@]}" >> "$log" 2>&1
    rc=$?
    tail -n 4 "$log" | sed 's/^/    /'
    if [ "$rc" -ne 0 ] || [ ! -s "$json" ]; then
        cleanup
        echo "abrun: RUN FAILED (rc=$rc): $name" >&2
        echo "abrun: log tail ($log):" >&2
        tail -n 25 "$log" | sed 's/^/    /' >&2
        fail=1
        if [ "$KEEPGOING" -eq 0 ]; then
            break
        fi
        continue
    fi
    CUR_NAME=""
    "$PY" - "$json" "$arm" "$RUN" "$round" "$idx" "$port" "$corpus" "$IMAGE" "$SCENARIOS" "$CONC" "$REQS" "$MAXTOK" "$WARM" "$TEMPERATURE" "$ABARGS" "$SEED" "${ARM_SPECS[$ai]}" ${BASE_ENVS[@]+"${BASE_ENVS[@]}"} <<'PYMETA'
import json
import os
import sys

(path, arm, run, rep, order_index, port, corpus, image, scenarios, conc, reqs,
 max_tokens, warm, temperature, ab_args, seed, spec) = sys.argv[1:18]
base_env = [entry for entry in sys.argv[18:] if entry.strip()]
arm_env = [part.strip() for part in spec.split("|")[1:] if part.strip()]
with open(path, "r", encoding="utf-8") as handle:
    data = json.load(handle)
data["arm"] = arm
data["run_id"] = run
data["repeat"] = int(rep)
data["plan"] = {
    "arm": arm,
    "run": run,
    "repeat": int(rep),
    "order_index": int(order_index),
    "port": int(port),
    "corpus": corpus,
    "seed": int(seed),
    "image": image,
    "scenarios": [text for text in scenarios.split(",") if text],
    "conc": conc,
    "reqs": int(reqs),
    "max_tokens": int(max_tokens),
    "warm": int(warm),
    "temperature": float(temperature),
    "args": ab_args,
    "base_env": base_env,
    "arm_env": arm_env,
}
temporary = path + ".tmp"
with open(temporary, "w", encoding="utf-8") as handle:
    json.dump(data, handle)
    handle.write("\n")
os.replace(temporary, path)
PYMETA
    mrc=$?
    if [ "$mrc" -ne 0 ]; then
        echo "abrun: cannot annotate $json with arm/plan metadata (rc=$mrc)" >&2
        fail=1
        if [ "$KEEPGOING" -eq 0 ]; then
            break
        fi
        continue
    fi
done

if [ "$fail" -ne 0 ]; then
    echo "abrun: at least one run failed or was not annotated." >&2
    echo "abrun: a missing run changes n and the CI, so this campaign is incomplete." >&2
    echo "abrun: fix the failure and rerun the campaign (or --keep-going to finish the" >&2
    echo "       plan; stats.py will then refuse the incomplete arm with n<2)." >&2
    exit 2
fi

shopt -s nullglob
files=("$OUT"/ab_${RUN}_*.json)
shopt -u nullglob
[ ${#files[@]} -gt 0 ] || die "no result files $OUT/ab_${RUN}_*.json"
[ ${#files[@]} -eq "$TOTAL" ] || echo "abrun: WARN expected $TOTAL result files, found ${#files[@]}" >&2

echo
if [ "$NO_STATS" -eq 1 ]; then
    echo "abrun: --no-stats; run the comparison with:"
    echo "  $stats_hint"
    exit 0
fi
echo "abrun: handing over to stats.py (metric=$METRIC scenario=$stats_scen conc=$stats_conc baseline=$stats_baseline)"
echo "  $stats_hint"
echo
"$PY" "$HERE/stats.py" "${files[@]}" --metric "$METRIC" --scenario "$stats_scen" --conc "$stats_conc" --baseline "$stats_baseline" --json "$OUT/ab_${RUN}_stats.json"
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "abrun: stats.py exited $rc (2=input, 3=config mismatch, 4=n<2): do not quote a verdict" >&2
    exit "$rc"
fi
echo
echo "abrun: done. Other slices of the same campaign:"
echo "  for sc in ${SCENARIOS//,/ }; do for c in ${CONC//,/ }; do"
echo "    $PY $HERE/stats.py $OUT/ab_${RUN}_*.json --metric per_stream_tok_s --scenario \$sc --conc \$c --baseline $stats_baseline"
echo "  done; done"
exit 0

