#!/usr/bin/env python3
"""stats.py - arm statistics and two-arm comparisons over bench result JSONs.

WHY
  One run per arm is not a measurement: run-to-run noise on this stand is 5-20 %,
  so a single A/A pair can "show" a 6 % effect in either direction. This tool takes
  N runs per arm (abrun.sh produces them, but any repeated ab.py / agentload.py runs
  work) and turns them into a mean with a CI and a two-arm test.

WHAT IT READS (schema is sniffed from the keys, no flag needed)
  bench/w64/ab.py:        {"name", "image", "env", "args", "gpus",
                           "groups":[{scenario, concurrency, requests, per_stream_tok_s,
                                      agg_tok_s, ttft_p50_s, wall_s, ...}]}
  bench/agentload.py:     {"config", "counts", "rates", "latency", "ttft", "tokens",
                           "queue_delay", "starvation", "tasks", ...}
                          (also accepts a "metrics" dict, e.g. goodput_tph/ttcs_p95_s)
  The arm name comes from the first of: --arm-field, top-level "arm" (abrun.sh writes
  it), --arm-regex on the file stem, top-level "name", the file stem minus a repeat
  suffix (_s11, _r2, ...). Repeats of one arm must carry the same arm name.

UNIT OF ANALYSIS
  One sample = one run (one JSON). Requests inside a run are NOT independent: they
  share the server, the corpus ring and the thermal state. n is the number of runs,
  and the CI is a run-to-run CI - which is what the A/B decision is about.

STATISTICS
  per arm:  n, mean, stdev (ddof=1), standard error, 95 % CI, min, max
            CI uses Student t for n <= 30 and the normal quantile for n > 30
  two arms: Welch t-test (no equal-variance assumption) and a seeded percentile
            bootstrap CI of the difference (10000 resamples by default)
  verdict:  DIFFERENT only when the bootstrap CI of the difference excludes 0 AND
            the Welch p < alpha AND the recorded configs match; a single point of
            disagreement is reported as BORDERLINE, never as a win.

CONFIG GUARD
  Arms are compared only if the JSONs say they ran under the same measurement
  conditions: image, args, gpus, model, scenarios, reqs, tokens/max-tokens,
  conc/slots, warm, temperature and the agentload knobs (turns, tool_wait,
  token_len, thinking, retries). A field that is not recorded on both sides is
  reported as "not recorded", not guessed.

  env is special because this harness uses env as the treatment axis. abrun.sh
  records plan.base_env (the --env baseline, identical for every arm) and
  plan.arm_env (the part after name|, the treatment). stats.py then hard-checks
  base_env and reports arm_env as a treatment delta; a mismatch inside one arm
  (the same arm name with different envs) is always refused. For legacy JSONs with
  no plan (no base/arm split) the whole env is compared strictly, as the spec asks;
  if the env difference is the intended treatment, pass --force and treat the
  verdict as forced, or rerun through abrun.sh. A hard mismatch prints every
  differing key and refuses the comparison (exit 3) unless --force is given; a
  forced comparison is marked FORCED and must not be quoted.

EXIT CODES
  0  ok (descriptive stats, and comparisons that could be made)
  2  usage / input error: unreadable JSON, unknown or missing metric, ambiguous group
  3  config mismatch: comparison refused (pass --force to override)
  4  cannot compare: an arm has n < 2 (a CI over one run is not a measurement)

EXAMPLES
  # goodput over three off-seed runs (agentload schema)
  stats.py bench/w64/results/e1_off_s1*.json --metric tasks_per_hour --show-values

  # decode tok/s at the edit fixture, c=1, over the abrun campaign (ab.py schema)
  stats.py bench/w64/results/ab_r1_*.json --metric per_stream_tok_s \
      --scenario edit --conc 1 --baseline off

  # same, but do not stop on a config difference (verdict marked FORCED)
  stats.py ... --metric per_stream_tok_s --scenario edit --conc 1 --force
"""

import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time

VERSION = 1
ALPHA_DEFAULT = 0.05
RESAMPLES_DEFAULT = 10000
SEED_DEFAULT = 1234
NORMAL_CUTOFF = 30            # n > 30: normal quantile, else Student t
ENV_ORDER = ("image", "schema", "env", "base_env", "arm_env", "args", "gpus", "model", "scenarios", "reqs",
             "tokens", "conc", "warm", "temperature", "turns", "tool_wait", "token_len",
             "thinking", "retries", "timeout", "task_timeout")
AGGREGATE_KEYS = ("mean", "stdev", "se", "ci")


# --------------------------------------------------------------------- distributions

def _betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta (Lentz, NR 6.4)."""
    maxit, eps, fpmin = 300, 3.0e-16, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc_reg(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _normal_two_sided_p(t):
    return math.erfc(abs(t) / math.sqrt(2.0))


def t_two_sided_p(t, df):
    """Two-sided p-value of Student t: P(|T| >= |t|)."""
    if df is None or not math.isfinite(df) or df <= 0.0 or df > 1.0e6:
        return _normal_two_sided_p(t)
    if t == 0.0:
        return 1.0
    return betainc_reg(0.5 * df, 0.5, df / (df + t * t))


def t_cdf(t, df):
    two = t_two_sided_p(t, df)
    return 1.0 - 0.5 * two if t >= 0.0 else 0.5 * two


def t_ppf(p, df):
    """Quantile of Student t by bisection (no scipy)."""
    lo, hi = -1.0, 1.0
    guard = 0
    while t_cdf(lo, df) > p and guard < 64:
        lo *= 2.0
        guard += 1
    while t_cdf(hi, df) < p and guard < 128:
        hi *= 2.0
        guard += 1
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------- small helpers

def pct(sorted_values, q):
    """Linear-interpolated quantile of an already sorted list."""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return sorted_values[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def norm_metric(metric):
    text = str(metric).strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    text = text.replace("/", "_per_")
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_")


def unit_of(metric):
    m = norm_metric(metric)
    if m in ("tasks_per_hour", "goodput_tph", "solved_per_hour", "throughput"):
        return "tasks/hour"
    if "tok_s" in m or "tok_per_s" in m or m in ("decode_tok_s", "prefill_tok_s",
                                                 "committed_tok_s_busy", "raw_tok_s_busy"):
        return "tok/s"
    if m.endswith("_ms"):
        return "ms"
    if m.endswith("_s"):
        return "s"
    if m.endswith("_rate") or m.endswith("_share") or m.endswith("_rel"):
        return "fraction"
    if m.startswith("tokens") or m.endswith("_tokens"):
        return "tokens"
    if m in ("solved", "tasks", "retries", "timeouts", "request_errors", "requests",
             "failed", "turns", "checks", "turn_passes"):
        return "count"
    return ""


def fmt_value(value, unit=""):
    if value is None:
        return "-"
    if unit == "count":
        return "%.0f" % value
    if unit == "tasks/hour":
        return "%.2f" % value
    if unit == "tok/s":
        return "%.1f" % value
    if unit == "s":
        return "%.4f" % value
    if unit == "ms":
        return "%.2f" % value
    if unit == "fraction":
        return "%.4f" % value
    if unit == "tokens":
        return "%.1f" % value
    ax = abs(value)
    if ax >= 10000:
        return "%.0f" % value
    if ax >= 1000:
        return "%.1f" % value
    if ax >= 100:
        return "%.2f" % value
    if ax >= 1:
        return "%.3f" % value
    if ax == 0:
        return "0"
    return "%.4g" % value


def fmt_p(p):
    if p is None:
        return "-"
    if p < 0.0001:
        return "<0.0001"
    return "%.4f" % p


def fmt_signed(value, unit=""):
    if value is None:
        return "-"
    return ("+" if value >= 0 else "-") + fmt_value(abs(value), unit)


def rel_diff(diff, base):
    if base is None or base == 0:
        return None
    return 100.0 * diff / abs(base)


def short(text, limit=400):
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "..."


# --------------------------------------------------------------------- distributions
# (statistics of one arm / of two arms)

def descriptive(values, alpha):
    n = len(values)
    mean = sum(values) / n
    out = {"n": n, "mean": mean, "stdev": None, "se": None, "ci": None,
           "ci_method": "n<2: no CI", "crit": None,
           "min": min(values), "max": max(values)}
    if n < 2:
        return out
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    if n > NORMAL_CUTOFF:
        crit = norm_ppf(1.0 - 0.5 * alpha)
        method = "normal (n>30)"
    else:
        crit = t_ppf(1.0 - 0.5 * alpha, n - 1)
        method = "t(df=%d)" % (n - 1)
    out.update({"stdev": sd, "se": se, "crit": crit, "ci_method": method,
                "ci": (mean - crit * se, mean + crit * se)})
    return out


def welch(a, b, alpha):
    """Welch t-test for mean(b) - mean(a); None when either arm has n < 2."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    sea2, seb2 = va / na, vb / nb
    se = math.sqrt(sea2 + seb2)
    diff = mb - ma
    if se == 0.0:
        t = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        df = float("inf")
        p = 1.0 if diff == 0.0 else 0.0
        crit = None
        t_ci = (diff, diff)
        method = "degenerate (zero stdev in both arms)"
    else:
        t = diff / se
        denom = (sea2 * sea2) / (na - 1) + (seb2 * seb2) / (nb - 1)
        df = (sea2 + seb2) ** 2 / denom if denom > 0.0 else float("inf")
        p = t_two_sided_p(t, df)
        if not math.isfinite(df) or df > NORMAL_CUTOFF:
            crit = norm_ppf(1.0 - 0.5 * alpha)
            method = "normal"
        else:
            crit = t_ppf(1.0 - 0.5 * alpha, df)
            method = "t(df=%.2f)" % df
        t_ci = (diff - crit * se, diff + crit * se)
    return {"mean_a": ma, "mean_b": mb, "diff": diff, "se_diff": se, "t": t, "df": df,
            "p": p, "crit": crit, "t_ci": t_ci, "ci_method": method}


def bootstrap_diff(a, b, resamples, alpha, seed_text):
    """Percentile bootstrap CI of mean(b) - mean(a); deterministic given seed_text."""
    rng = random.Random(seed_text)
    na, nb = len(a), len(b)
    diffs = []
    for _ in range(resamples):
        sa = 0.0
        for _ in range(na):
            sa += a[rng.randrange(na)]
        sb = 0.0
        for _ in range(nb):
            sb += b[rng.randrange(nb)]
        diffs.append(sb / nb - sa / na)
    diffs.sort()
    return pct(diffs, 0.5 * alpha), pct(diffs, 1.0 - 0.5 * alpha)


# --------------------------------------------------------------------- metrics

AB_ALIASES = {
    "tok_s": "per_stream_tok_s",
    "tok_per_s": "per_stream_tok_s",
    "per_stream": "per_stream_tok_s",
    "per_stream_tok_s": "per_stream_tok_s",
    "tok_s_per_stream": "per_stream_tok_s",
    "tok_per_s_per_stream": "per_stream_tok_s",
    "agg": "agg_tok_s",
    "agg_tok_s": "agg_tok_s",
    "tok_s_agg": "agg_tok_s",
    "tok_per_s_agg": "agg_tok_s",
    "throughput": "agg_tok_s",
    "ttft": "ttft_p50_s",
    "ttft_p50": "ttft_p50_s",
    "ttft_p50_s": "ttft_p50_s",
    "ttft_p95": "ttft_p95_s",
    "ttft_p95_s": "ttft_p95_s",
    "ttft_max": "ttft_max_s",
    "ttft_max_s": "ttft_max_s",
    "tok_s_p50": "tok_s_p50",
    "tok_per_s_p50": "tok_s_p50",
    "wall": "wall_s",
    "wall_s": "wall_s",
    "out_tokens": "out_tokens",
    "requests": "requests",
    "concurrency": "concurrency",
}

AB_DERIVED = ("ttft_p95_s", "ttft_max_s", "tok_s_p50", "requests")
AB_GROUP_KEYS = ("scenario", "concurrency", "wall_s", "out_tokens", "agg_tok_s",
                 "per_stream_tok_s", "ttft_p50_s")

AGENTLOAD_PATHS = {
    "tasks_per_hour": [("rates", "tasks_per_hour"), ("metrics", "goodput_tph"),
                       ("metrics", "tasks_per_hour")],
    "goodput_tph": [("metrics", "goodput_tph"), ("rates", "tasks_per_hour")],
    "solved_per_hour": [("metrics", "goodput_tph"), ("rates", "tasks_per_hour")],
    "success_rate": [("rates", "success_rate"), ("metrics", "success_rate")],
    "clean_rate": [("rates", "clean_rate"), ("metrics", "clean_rate")],
    "check_pass_rate": [("rates", "check_pass_rate"), ("metrics", "check_pass_rate")],
    "ttcs_p50_s": [("latency", "ttcs_p50_s"), ("metrics", "ttcs_p50_s")],
    "ttcs_p95_s": [("latency", "ttcs_p95_s"), ("metrics", "ttcs_p95_s")],
    "ttcs_mean_s": [("latency", "ttcs_mean_s"), ("metrics", "ttcs_mean_s")],
    "ttft_p50_s": [("ttft", "p50_s"), ("metrics", "ttft_p50_s")],
    "ttft_p95_s": [("ttft", "p95_s"), ("metrics", "ttft_p95_s")],
    "tokens_per_task": [("tokens", "per_task"), ("metrics", "tokens_per_task")],
    "tokens_per_solved_task": [("tokens", "per_solved_task"),
                               ("metrics", "tokens_per_solved_task")],
    "queue_p50_s": [("queue_delay", "p50_s"), ("metrics", "queue_p50_s")],
    "queue_p95_s": [("queue_delay", "p95_s"), ("metrics", "queue_p95_s")],
    "starvation_total_s": [("starvation", "total_s"), ("metrics", "starvation_total")],
    "starvation_max_slot_s": [("starvation", "max_slot_s"),
                              ("metrics", "starvation_max_slot_s")],
    "wall_s": [("run", "wall_s"), ("metrics", "wall_s")],
    "solved": [("counts", "solved"), ("metrics", "solved")],
    "tasks": [("counts", "tasks"), ("metrics", "tasks")],
    "failed": [("counts", "failed"), ("metrics", "failed")],
    "retries": [("counts", "retries"), ("metrics", "retries")],
    "timeouts": [("counts", "timeouts"), ("metrics", "timeouts")],
    "request_errors": [("counts", "request_errors"), ("metrics", "request_errors")],
    "checks": [("counts", "checks"), ("metrics", "checks")],
    "turns": [("counts", "turns_planned"), ("metrics", "turns")],
}


def dig(payload, keys):
    cur = payload
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def ab_group(d, scenario, conc, path):
    groups = [g for g in (d.get("groups") or []) if isinstance(g, dict)]
    if not groups:
        return None, "no groups[] in %s" % os.path.basename(path)
    selected = groups
    if scenario is not None:
        selected = [g for g in selected if g.get("scenario") == scenario]
    if conc is not None:
        selected = [g for g in selected
                    if g.get("concurrency") is not None and int(g["concurrency"]) == conc]
    if len(selected) == 1:
        return selected[0], ""
    available = sorted({(str(g.get("scenario")), g.get("concurrency")) for g in groups})
    if not selected:
        return None, ("no group matches scenario=%r conc=%r in %s; available: %s"
                      % (scenario, conc, os.path.basename(path), available))
    return None, ("%d groups match scenario=%r conc=%r in %s (%s); narrow the filter "
                  "with --scenario and --conc" % (
                      len(selected), scenario, conc, os.path.basename(path),
                      [(g.get("scenario"), g.get("concurrency")) for g in selected]))


def ab_metric(d, metric, scenario, conc, path):
    group, why = ab_group(d, scenario, conc, path)
    if group is None:
        return None, why
    key = AB_ALIASES.get(norm_metric(metric), norm_metric(metric))
    if key in ("ttft_p95_s", "ttft_max_s", "tok_s_p50", "requests"):
        requests = [r for r in (group.get("requests") or []) if isinstance(r, dict)]
        if key == "requests":
            return float(len(group.get("requests") or [])), ""
        if key in ("ttft_p95_s", "ttft_max_s"):
            values = [float(r["ttft_s"]) for r in requests if r.get("ttft_s") is not None]
            if not values:
                return None, "no per-request ttft_s in the selected group (%s)" % os.path.basename(path)
            values.sort()
            if key == "ttft_max_s":
                return values[-1], ""
            return pct(values, 0.95), ""
        values = [float(r["tok_s"]) for r in requests if r.get("tok_s") is not None]
        if not values:
            return None, "no per-request tok_s in the selected group (%s)" % os.path.basename(path)
        values.sort()
        return pct(values, 0.5), ""
    if key in group and isinstance(group[key], (int, float)):
        return float(group[key]), ""
    known = sorted(set(AB_GROUP_KEYS) | set(AB_DERIVED))
    return None, ("unknown metric %r for ab.py groups in %s; known: %s"
                  % (metric, os.path.basename(path), known))


def agentload_metric(d, metric, path):
    key = norm_metric(metric)
    candidates = AGENTLOAD_PATHS.get(key)
    if candidates is None:
        if "." in str(metric):
            value = dig(d, [p for p in str(metric).split(".") if p])
            if isinstance(value, (int, float)):
                return float(value), ""
            return None, "metric path %r not found in %s" % (metric, os.path.basename(path))
        value = d.get(str(metric))
        if isinstance(value, (int, float)):
            return float(value), ""
        known = sorted(AGENTLOAD_PATHS) + ["<section>.<field>, e.g. latency.ttcs_p95_s"]
        return None, ("unknown metric %r for agentload results in %s; known: %s"
                      % (metric, os.path.basename(path), known))
    for candidate in candidates:
        value = dig(d, candidate)
        if isinstance(value, (int, float)):
            return float(value), ""
    tried = [".".join(c) for c in candidates]
    return None, ("metric %r is not recorded in %s (tried %s)"
                  % (metric, os.path.basename(path), tried))


# --------------------------------------------------------------------- schema / arms

def detect_schema(d):
    if isinstance(d.get("groups"), list):
        return "ab"
    if isinstance(d.get("rates"), dict) or isinstance(d.get("metrics"), dict):
        return "agentload"
    if isinstance(d.get("counts"), dict) and isinstance(d.get("tasks"), list):
        return "agentload"
    return None


SEED_SUFFIX = re.compile(r"^(?P<base>.+?)[._-](?:s|seed|r|rep|run)\d+$", re.IGNORECASE)


def arm_from_stem(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    previous = None
    while previous != stem:
        previous = stem
        match = SEED_SUFFIX.match(stem)
        if match:
            stem = match.group("base")
    return stem


def arm_of(path, d, args):
    if args.arm_field:
        value = dig(d, [p for p in args.arm_field.split(".") if p])
        if value is None or str(value).strip() == "":
            raise KeyError("field %r is missing/empty" % args.arm_field)
        return str(value).strip()
    value = d.get("arm")
    if value is not None and str(value).strip() != "":
        return str(value).strip()
    if args.arm_regex:
        match = re.search(args.arm_regex, os.path.splitext(os.path.basename(path))[0])
        if not match:
            raise KeyError("arm-regex %r does not match %r"
                           % (args.arm_regex, os.path.basename(path)))
        return match.group(1) if match.groups() else match.group(0)
    value = d.get("name")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return arm_from_stem(path)


# --------------------------------------------------------------------- configs

def env_norm(env):
    if not env:
        return None
    items = []
    for item in env:
        text = str(item).strip()
        if not text:
            continue
        if "=" in text:
            key, val = text.split("=", 1)
            items.append("%s=%s" % (key.strip(), val.strip()))
        else:
            items.append(text)
    return tuple(sorted(set(items))) if items else None


def config_of(d, schema):
    plan = d.get("plan") if isinstance(d.get("plan"), dict) else {}
    cfg = {}
    if schema == "ab":
        groups = [g for g in (d.get("groups") or []) if isinstance(g, dict)]
        cfg["image"] = d.get("image") or plan.get("image")
        cfg["schema"] = "ab"
        cfg["env"] = env_norm(d.get("env") or plan.get("env"))
        cfg["base_env"] = (env_norm(plan.get("base_env")) or ()) \
            if "base_env" in plan else None
        cfg["arm_env"] = (env_norm(plan.get("arm_env")) or ()) \
            if "arm_env" in plan else None
        cfg["args"] = d.get("args") or plan.get("args")
        cfg["gpus"] = d.get("gpus") or plan.get("gpus")
        cfg["scenarios"] = tuple(sorted({str(g.get("scenario")) for g in groups
                                         if g.get("scenario") is not None}))
        cfg["reqs"] = tuple(sorted({len(g.get("requests") or []) for g in groups}))
        cfg["tokens"] = plan.get("max_tokens", d.get("max_tokens"))
        conc = {g.get("concurrency") for g in groups if g.get("concurrency") is not None}
        cfg["conc"] = tuple(sorted(int(c) for c in conc)) or None
        cfg["warm"] = plan.get("warm")
        cfg["temperature"] = plan.get("temperature")
    else:
        cfg["image"] = d.get("image") or plan.get("image")
        cfg["schema"] = "agentload"
        cfg["env"] = env_norm(d.get("env") or plan.get("env"))
        cfg["args"] = plan.get("args")
        cfg["gpus"] = plan.get("gpus")
        cfg["model"] = d.get("model")
        knobs = d.get("config") if isinstance(d.get("config"), dict) else {}
        mix = knobs.get("mix")
        if not mix:
            mix = sorted({t.get("type") for t in (d.get("tasks") or [])
                          if isinstance(t, dict) and t.get("type")})
        cfg["scenarios"] = tuple(mix or [])
        cfg["reqs"] = knobs.get("tasks")
        cfg["tokens"] = knobs.get("max_tokens")
        cfg["conc"] = knobs.get("slots")
        cfg["warm"] = knobs.get("warm")
        cfg["temperature"] = knobs.get("temperature")
        for key in ("turns", "tool_wait", "token_len", "thinking", "retries", "timeout",
                    "task_timeout"):
            value = knobs.get(key)
            if value is not None:
                cfg[key] = value
    return cfg


def cfg_order(cfg):
    keys = [k for k in ENV_ORDER if k in cfg]
    keys += sorted(k for k in cfg if k not in keys)
    return keys


def describe_cfg(cfg, limit=240):
    parts = []
    for key in cfg_order(cfg):
        value = cfg[key]
        if key == "env" and cfg.get("base_env") is not None:
            continue            # shown as base_env + arm_env
        if value is None:
            continue
        elif isinstance(value, tuple):
            if not value:
                parts.append("%s=(none)" % key)
            else:
                parts.append("%s=%s" % (key, short(",".join(str(v) for v in value), limit)))
        else:
            parts.append("%s=%s" % (key, short(value, limit)))
    return " ".join(parts)


def config_diff(cfg_a, cfg_b, within_arm=False):
    """Return (differences, unrecorded, checked, treatment) between two configs.

    differences: hard measurement-condition mismatches -> the comparison is refused
    unrecorded:  keys only one side records (never guessed)
    checked:     keys both sides record and that are equal
    treatment:   per-arm env (abrun.sh plan.arm_env): the treatment, not a mismatch
    """
    diffs, unrecorded, checked, treatment = [], [], [], []
    keys = []
    for key in ENV_ORDER + tuple(k for k in cfg_a if k not in ENV_ORDER) + \
            tuple(k for k in cfg_b if k not in ENV_ORDER and k not in cfg_a):
        if key not in keys:
            keys.append(key)
    split_env = (cfg_a.get("base_env") is not None
                 and cfg_b.get("base_env") is not None and not within_arm)
    for key in keys:
        if key == "env" and split_env:
            continue            # env = base_env + arm_env, both handled below
        a = cfg_a.get(key)
        b = cfg_b.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None:
            unrecorded.append(key)
            continue
        if key == "arm_env" and split_env:
            if a != b:
                treatment.append((key, a, b))
            else:
                checked.append(key)
            continue
        if a == b:
            checked.append(key)
            continue
        diffs.append((key, a, b))
    return diffs, unrecorded, checked, treatment


def describe_diff(key, a, b):
    if isinstance(a, tuple) or isinstance(b, tuple):
        sa = set(a or ())
        sb = set(b or ())
        only_a = sorted(sa - sb)
        only_b = sorted(sb - sa)
        pieces = []
        if only_a:
            pieces.append("baseline only: " + short(", ".join(map(str, only_a)), 300))
        if only_b:
            pieces.append("arm only: " + short(", ".join(map(str, only_b)), 300))
        return "; ".join(pieces) or "differ"
    return short("baseline=%r arm=%r" % (a, b), 400)


# --------------------------------------------------------------------- loading

def expand_inputs(paths):
    out = []
    for path in paths:
        if os.path.isdir(path):
            out.extend(sorted(glob.glob(os.path.join(path, "*.json"))))
        elif any(ch in path for ch in "*?["):
            out.extend(sorted(glob.glob(path)))
        else:
            out.append(path)
    seen, unique = set(), []
    for path in out:
        absolute = os.path.abspath(path)
        if absolute in seen:
            continue
        seen.add(absolute)
        unique.append(path)
    return unique


def load_records(paths, args):
    """Read every JSON, classify it, resolve arm + metric value + config."""
    records = []
    errors = []
    skipped = []
    for path in expand_inputs(paths):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as exc:
            errors.append("%s: cannot read JSON: %s" % (path, exc))
            continue
        if not isinstance(payload, dict):
            errors.append("%s: top level is not a JSON object" % path)
            continue
        schema = detect_schema(payload)
        if schema is None:
            if (os.path.basename(path).endswith("_stats.json")
                    or payload.get("tool") == "stats.py"):
                skipped.append(path)    # stats.py --json output caught by the same glob
                continue
            errors.append("%s: neither an ab.py (groups) nor an agentload.py "
                          "(rates/counts/tasks) result" % path)
            continue
        if schema == "agentload" and args.scenario is not None:
            errors.append("%s: --scenario is an ab.py group filter; agentload results "
                          "record the task mix in config.mix (not scenarios)" % path)
            continue
        if schema == "agentload" and args.conc is not None:
            errors.append("%s: --conc is an ab.py group filter; agentload results record "
                          "concurrency in config.slots" % path)
            continue
        try:
            arm = arm_of(path, payload, args)
        except KeyError as exc:
            errors.append("%s: %s" % (path, exc))
            continue
        if schema == "ab":
            value, why = ab_metric(payload, args.metric, args.scenario, args.conc, path)
        else:
            value, why = agentload_metric(payload, args.metric, path)
        if value is None:
            errors.append("%s: %s" % (path, why))
            continue
        if not math.isfinite(value):
            errors.append("%s: metric %r is not finite (%r)"
                          % (path, args.metric, value))
            continue
        cfg = config_of(payload, schema)
        warnings = []
        if schema == "agentload":
            counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
            tasks = counts.get("tasks") or 0
            solved = counts.get("solved") or 0
            if tasks and solved == 0:
                warnings.append("%s: solved 0 of %d tasks - this is a gate failure "
                                "(warmup_zero), not a slow run; its value is not a "
                                "measurement" % (path, tasks))
        records.append({"file": path, "arm": arm, "schema": schema,
                        "value": float(value), "config": cfg,
                        "name": payload.get("name"), "warnings": warnings})
    return records, errors, skipped


def group_arms(records):
    arms, order = {}, []
    for record in records:
        name = record["arm"]
        if name not in arms:
            arms[name] = {"files": [], "values": [], "config": record["config"],
                          "schema": record["schema"], "mixed": []}
            order.append(name)
        arm = arms[name]
        if arm["schema"] != record["schema"]:
            raise SystemExit("stats.py: arm %r mixes ab.py and agentload.py results "
                             "(%s); that is not a like-for-like arm" % (name, record["file"]))
        diffs, _, _, _ = config_diff(arm["config"], record["config"], within_arm=True)
        if diffs:
            arm["mixed"].append((record["file"], diffs))
        arm["files"].append(record["file"])
        arm["values"].append(record["value"])
    return arms, order


# --------------------------------------------------------------------- printing

def print_table(order, arms, alpha, unit):
    name_width = max([len("arm")] + [len(name) for name in order])
    header = "%-*s  %3s  %13s  %11s  %11s  %-25s  %11s  %11s" % (
        name_width, "arm", "n", "mean", "stdev", "se", "95% CI", "min", "max")
    print(header)
    for name in order:
        values = arms[name]["values"]
        stats = descriptive(values, alpha)
        ci = "-"
        if stats["ci"] is not None:
            ci = "[%s, %s]" % (fmt_value(stats["ci"][0], unit),
                               fmt_value(stats["ci"][1], unit))
        print("%-*s  %3d  %13s  %11s  %11s  %-25s  %11s  %11s" % (
            name_width, name, stats["n"],
            fmt_value(stats["mean"], unit),
            fmt_value(stats["stdev"], unit) if stats["stdev"] is not None else "-",
            fmt_value(stats["se"], unit) if stats["se"] is not None else "-",
            ci,
            fmt_value(stats["min"], unit), fmt_value(stats["max"], unit)))
    return name_width


def print_samples(order, arms, unit):
    print("samples (one sample = one run):")
    for name in order:
        print("  %s" % name)
        for path, value in zip(arms[name]["files"], arms[name]["values"]):
            try:
                shown = os.path.relpath(path)
            except ValueError:
                shown = path
            print("    %-62s  %s" % (shown, fmt_value(value, unit)))


def print_configs(order, arms):
    print("configs (recorded in the JSONs; a comparison needs these to match):")
    for name in order:
        arm = arms[name]
        print("  %-*s  %s" % (max([len(n) for n in order] + [4]), name,
                              describe_cfg(arm["config"])))
        if arm["mixed"]:
            print("    MIXED CONFIG inside this arm (same arm name, different settings):")
            for path, diffs in arm["mixed"]:
                print("      %s: %s" % (path, "; ".join(
                    "%s (%s)" % (key, describe_diff(key, a, b)) for key, a, b in diffs)))


def print_arm_validation(order, arms, force):
    """Return 0, or 3 if an arm mixes configs and --force was not given."""
    code = 0
    for name in order:
        if not arms[name]["mixed"]:
            continue
        if force:
            print("WARN: arm %r mixes configs; continuing because of --force" % name)
        else:
            print("REFUSED: arm %r mixes configs (files above); fix the run set or pass "
                  "--force" % name)
            code = 3
    return code


def comparison_block(name_a, name_b, arms, args, unit):
    """Print one comparison; return (exit_code, payload_or_None)."""
    values_a = arms[name_a]["values"]
    values_b = arms[name_b]["values"]
    stats_a = descriptive(values_a, args.alpha)
    stats_b = descriptive(values_b, args.alpha)
    diffs, unrecorded, checked, treatment = config_diff(arms[name_a]["config"],
                                                        arms[name_b]["config"])
    mixed = bool(arms[name_a]["mixed"] or arms[name_b]["mixed"])
    print()
    print("comparison: %s (baseline) vs %s" % (name_a, name_b))
    print("  n            %d vs %d" % (stats_a["n"], stats_b["n"]))
    print("  mean         %s vs %s   %s" % (
        fmt_value(stats_a["mean"], unit), fmt_value(stats_b["mean"], unit),
        "(%s%s)" % (unit, "" if unit else "units")))
    if stats_a["ci"] and stats_b["ci"]:
        print("  95%% CI       [%s, %s] vs [%s, %s]" % (
            fmt_value(stats_a["ci"][0], unit), fmt_value(stats_a["ci"][1], unit),
            fmt_value(stats_b["ci"][0], unit), fmt_value(stats_b["ci"][1], unit)))
    if diffs:
        print("  config       MISMATCH - refusing to compare:" if not args.force else
              "  config       MISMATCH (forced by --force; the verdict is not quotable):")
        for key, a, b in diffs:
            print("    %-12s %s" % (key, describe_diff(key, a, b)))
    else:
        print("  config       MATCH%s" % (", mixed arm" if mixed else ""))
    if treatment:
        print("  treatment    env declared per arm (the treatment; base env matched):")
        for key, a, b in treatment:
            print("    %-12s %s" % (key, describe_diff(key, a, b)))
    if unrecorded:
        print("  not recorded %s (cannot be verified; not guessed)"
              % ", ".join(unrecorded))
    if mixed and not diffs:
        if not args.force:
            print("  verdict      REFUSED - an arm mixes configs inside itself (see above); "
                  "fix the run set or pass --force")
            return 3, {"baseline": name_a, "arm": name_b, "verdict": "REFUSED",
                       "config_match": False,
                       "reason": "mixed config inside an arm",
                       "config_diffs": [], "unrecorded": unrecorded,
                       "checked": checked, "n_a": stats_a["n"], "n_b": stats_b["n"],
                       "mean_a": stats_a["mean"], "mean_b": stats_b["mean"]}
        print("  config       WARNING: an arm mixes configs inside itself (see above)")
    if diffs and not args.force:
        print("  verdict      REFUSED - configs differ; run both arms with abrun.sh "
              "(--image/--env/--scenarios/--reqs/--max-tokens fixed) or pass --force")
        return 3, {"baseline": name_a, "arm": name_b, "verdict": "REFUSED",
                   "config_match": False,
                   "config_diffs": [{"key": k, "baseline": a if not isinstance(a, tuple)
                                     else list(a), "arm": b if not isinstance(b, tuple)
                                     else list(b)} for k, a, b in diffs],
                   "unrecorded": unrecorded, "checked": checked,
                   "treatment_env": [{"key": k, "baseline": a if not isinstance(a, tuple)
                                      else list(a), "arm": b if not isinstance(b, tuple)
                                      else list(b)} for k, a, b in treatment],
                   "n_a": stats_a["n"], "n_b": stats_b["n"],
                   "mean_a": stats_a["mean"], "mean_b": stats_b["mean"]}
    if stats_a["n"] < 2 or stats_b["n"] < 2:
        print("  verdict      REFUSED - n<2: a CI over one run is not a measurement.")
        print("               Run each arm >=2 times (abrun.sh --reps), then rerun.")
        return 4, {"baseline": name_a, "arm": name_b, "verdict": "REFUSED",
                   "config_match": not diffs, "reason": "n<2",
                   "n_a": stats_a["n"], "n_b": stats_b["n"],
                   "mean_a": stats_a["mean"], "mean_b": stats_b["mean"]}
    test = welch(values_a, values_b, args.alpha)
    seed_text = "%d|%s|%s|%s" % (args.seed, norm_metric(args.metric), name_a, name_b)
    boot_lo, boot_hi = bootstrap_diff(values_a, values_b, args.resamples, args.alpha,
                                      seed_text)
    diff = test["diff"]
    diff_rel = rel_diff(diff, test["mean_a"])
    print("  difference   %s%s   (arm - baseline)" % (
        fmt_signed(diff, unit),
        "" if diff_rel is None else "  (%+.2f%%)" % diff_rel))
    print("  Welch t      t=%s, df=%.2f, p=%s" % (
        ("%.3f" % test["t"]) if math.isfinite(test["t"]) else ("inf" if test["t"] > 0 else "-inf"),
        test["df"] if math.isfinite(test["df"]) else float("inf"), fmt_p(test["p"])))
    print("  t-CI        95%% of diff: [%s, %s]  (%s)" % (
        fmt_value(test["t_ci"][0], unit), fmt_value(test["t_ci"][1], unit),
        test["ci_method"]))
    print("  bootstrap   95%% CI of diff: [%s, %s]  (%d resamples, seed=%r)" % (
        fmt_value(boot_lo, unit), fmt_value(boot_hi, unit), args.resamples, seed_text))
    excludes_zero = (boot_lo > 0.0 and boot_hi > 0.0) or (boot_lo < 0.0 and boot_hi < 0.0)
    welch_sig = test["p"] < args.alpha
    if not excludes_zero:
        verdict = "NO DIFFERENCE"
        reason = "the bootstrap CI of the difference includes 0"
        if welch_sig:
            reason += " (Welch p=%s is small, bootstrap is not)" % fmt_p(test["p"])
    elif welch_sig:
        verdict = "DIFFERENT"
        reason = "the bootstrap CI excludes 0 and Welch p<%s" % fmt_p(args.alpha)
    else:
        verdict = "BORDERLINE"
        reason = ("the bootstrap CI excludes 0 but Welch p=%s >= alpha=%s; "
                  "do not call it" % (fmt_p(test["p"]), fmt_p(args.alpha)))
    if diffs or mixed:
        verdict = "FORCED: " + verdict
        reason = "configs differ; " + reason
    print("  verdict      %s - %s" % (verdict, reason))
    payload = {"baseline": name_a, "arm": name_b, "verdict": verdict, "reason": reason,
               "config_match": not diffs and not mixed,
               "config_diffs": [{"key": k, "baseline": a if not isinstance(a, tuple)
                                 else list(a), "arm": b if not isinstance(b, tuple)
                                 else list(b)} for k, a, b in diffs],
               "unrecorded": unrecorded, "checked": checked,
               "treatment_env": [{"key": k, "baseline": a if not isinstance(a, tuple)
                                  else list(a), "arm": b if not isinstance(b, tuple)
                                  else list(b)} for k, a, b in treatment],
               "n_a": stats_a["n"], "n_b": stats_b["n"],
               "mean_a": test["mean_a"], "mean_b": test["mean_b"], "diff": diff,
               "diff_rel_pct": diff_rel, "welch_t": test["t"], "welch_df": test["df"],
               "welch_p": test["p"], "t_ci95": list(test["t_ci"]),
               "bootstrap_ci95": [boot_lo, boot_hi], "bootstrap_seed": seed_text,
               "resamples": args.resamples}
    return 0, payload


# --------------------------------------------------------------------- cli

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="stats.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=("Arm statistics and two-arm comparisons over bench result JSONs "
                     "(ab.py and agentload.py schemas are sniffed).\n"
                     "One sample = one run (one JSON file); requests inside a run are "
                     "not independent."),
        epilog=("examples:\n"
                "  stats.py bench/w64/results/e1_off_s1*.json --metric tasks_per_hour "
                "--show-values\n"
                "  stats.py bench/w64/results/ab_r1_*.json --metric per_stream_tok_s \\\n"
                "      --scenario edit --conc 1 --baseline off\n"
                "  stats.py a.json b.json --metric tasks_per_hour --json out.json\n"
                "\nmetric names:\n"
                "  agentload: tasks_per_hour (goodput_tph), ttcs_p50_s, ttcs_p95_s, "
                "ttft_p50_s,\n"
                "             ttft_p95_s, success_rate, tokens_per_task, queue_p95_s, "
                "starvation_total_s,\n"
                "             solved, tasks, retries, timeouts, wall_s, or "
                "<section>.<field>\n"
                "  ab.py:     per_stream_tok_s (tok_s), agg_tok_s, ttft_p50_s, "
                "ttft_p95_s, wall_s,\n"
                "             tok_s_p50, out_tokens, requests; --scenario and --conc "
                "select the group\n"
                "\nverdict rule: DIFFERENT only when the bootstrap CI of the "
                "difference excludes 0 AND\nWelch p < alpha AND the recorded configs "
                "match; anything else is not a win."))
    parser.add_argument("results", nargs="+", metavar="JSON",
                        help="result JSON files, directories or globs")
    parser.add_argument("--metric", required=True,
                        help="metric to analyse (see the list below)")
    parser.add_argument("--scenario", default=None,
                        help="ab.py fixture scenario (edit, edit2, repeat, fresh, tool)")
    parser.add_argument("--conc", type=int, default=None,
                        help="ab.py group concurrency (1, 4, ...)")
    parser.add_argument("--baseline", default=None, metavar="ARM",
                        help="arm every other arm is compared against "
                             "(required for >2 arms)")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH",
                        help="also write a machine-readable summary here")
    parser.add_argument("--force", action="store_true",
                        help="compare even when the recorded configs differ "
                             "(the verdict is marked FORCED)")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT,
                        help="bootstrap seed (default %d)" % SEED_DEFAULT)
    parser.add_argument("--resamples", type=int, default=RESAMPLES_DEFAULT,
                        help="bootstrap resamples (default %d)" % RESAMPLES_DEFAULT)
    parser.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                        help="significance level (default %.2f)" % ALPHA_DEFAULT)
    parser.add_argument("--arm-field", default=None, metavar="FIELD",
                        help="JSON field with the arm name (dotted path allowed)")
    parser.add_argument("--arm-regex", default=None, metavar="REGEX",
                        help="regex with one group applied to the file stem")
    parser.add_argument("--show-values", action="store_true",
                        help="print every run and its value under the table")
    parser.add_argument("--version", action="version", version="stats.py %d" % VERSION)
    args = parser.parse_args(argv)
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must be in (0, 1)")
    if args.resamples < 100:
        parser.error("--resamples must be >= 100")
    return args


def jsonable(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    return value


def main(argv=None):
    args = parse_args(argv)
    records, errors, skipped = load_records(args.results, args)
    for path in skipped:
        print("stats.py: note: skipped %s (stats.py --json output, not a run)" % path,
              file=sys.stderr)
    warnings = [text for record in records for text in record.get("warnings") or []]
    for text in warnings:
        print("stats.py: WARN " + text, file=sys.stderr)
    if errors:
        print("stats.py: cannot use the input as asked:", file=sys.stderr)
        for line in errors:
            print("  " + line, file=sys.stderr)
        print("stats.py: refusing to drop runs silently (a missing run changes n and "
              "the CI).", file=sys.stderr)
        return 2
    if not records:
        print("stats.py: no result JSON found in %s" % (args.results,), file=sys.stderr)
        return 2
    try:
        arms, order = group_arms(records)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2
    unit = unit_of(args.metric)
    print("stats.py  metric=%s  unit=%s  alpha=%.3f  version=%d" % (
        args.metric, unit or "-", args.alpha, VERSION))
    print("inputs: %d run(s), %d arm(s); per-arm CI: Student t for n<=%d, normal for "
          "n>%d; bootstrap: %d resamples, seed=%d" % (
              len(records), len(order), NORMAL_CUTOFF, NORMAL_CUTOFF,
              args.resamples, args.seed))
    if args.scenario is not None or args.conc is not None:
        print("group filter: scenario=%r conc=%r" % (args.scenario, args.conc))
    print()
    print("per-arm (a sample is one run = one JSON; request-level values are not "
          "independent):")
    print_table(order, arms, args.alpha, unit)
    print("ci: " + "; ".join("%s %s" % (name, descriptive(arms[name]["values"],
                                                          args.alpha)["ci_method"])
                             for name in order))
    if args.show_values:
        print()
        print_samples(order, arms, unit)
    print()
    print_configs(order, arms)
    code = print_arm_validation(order, arms, args.force)
    if code and not args.force:
        code = 3

    comparisons = []
    if len(order) == 1:
        print()
        print("no comparison: one arm. Give the runs of a second arm, or use --baseline "
              "with >=2 arms.")
    else:
        if args.baseline is not None:
            if args.baseline not in arms:
                print("stats.py: --baseline %r is not one of the arms: %s"
                      % (args.baseline, ", ".join(order)), file=sys.stderr)
                return 2
            pairs = [(args.baseline, name) for name in order if name != args.baseline]
        elif len(order) == 2:
            pairs = [(order[0], order[1])]
        else:
            print("stats.py: %d arms; pass --baseline NAME so the reference is explicit"
                  % len(order), file=sys.stderr)
            return 2
        for name_a, name_b in pairs:
            pair_code, payload = comparison_block(name_a, name_b, arms, args, unit)
            comparisons.append(payload)
            if pair_code:
                if code in (0,):
                    code = pair_code
                elif pair_code == 3:
                    code = 3

    if args.json_out:
        payload = {
            "tool": "stats.py", "version": VERSION,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "metric": args.metric, "unit": unit, "alpha": args.alpha,
            "seed": args.seed, "resamples": args.resamples,
            "scenario": args.scenario, "conc": args.conc,
            "inputs": [os.path.abspath(p) for p in expand_inputs(args.results)],
            "warnings": warnings,
            "skipped_inputs": skipped,
            "arms": {},
            "comparisons": comparisons,
            "exit_code": code,
        }
        for name in order:
            stats = descriptive(arms[name]["values"], args.alpha)
            payload["arms"][name] = {
                "n": stats["n"], "mean": stats["mean"], "stdev": stats["stdev"],
                "se": stats["se"], "ci95": list(stats["ci"]) if stats["ci"] else None,
                "ci_method": stats["ci_method"], "min": stats["min"], "max": stats["max"],
                "values": arms[name]["values"], "files": arms[name]["files"],
                "config": jsonable(arms[name]["config"]),
            }
        folder = os.path.dirname(os.path.abspath(args.json_out))
        if folder:
            os.makedirs(folder, exist_ok=True)
        temporary = args.json_out + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(jsonable(payload), handle, indent=1, sort_keys=False)
            handle.write("\n")
        os.replace(temporary, args.json_out)
        print()
        print("wrote %s" % args.json_out)
    return code


if __name__ == "__main__":
    sys.exit(main())


