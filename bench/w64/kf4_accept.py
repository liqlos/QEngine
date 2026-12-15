#!/usr/bin/env python3
"""kf4_accept.py - KF4 against INT6: acceptance length, speed, parity and goodput on one bench.

Collector, called by kf4_accept.sh after every run:

    kf4_accept.py --collect --name kfa_1_kf4 --dir bench/w64/results --port 18161 --ref kfa_2_int6

Reads <dir>/<name>.json (the ab.py record of the run), parses the container log for the
"[stats] SpecDecoding metrics" lines of the MEASURED requests only, takes the end-of-run /api/stats
snapshot, compares the replies with the reference run through parity.py, and writes three sidecars
next to the run record: <name>.spec.json, <name>.stats.json, <name>.parity.json.
--refresh-parity rewrites the parity sidecar of every run against one reference.

Summarizer, the default mode:

    kf4_accept.py [--dir DIR] [--prefix kfa_] [--alpha 0.05] [--resamples 10000] [--seed 1234]

prints one table (checkpoint | n | tok/s c1 | tok/s c4 | AL | accepted/drafted | tokens/step |
parity | tasks/h) with mean +- stdev, the per-metric comparison with the rules of bench/w64/stats.py
(bootstrap 95% CI of the difference and Welch t: DIFFERENT only when the CI excludes 0 and
p < alpha, NO DIFFERENCE when it includes 0, BORDERLINE otherwise, REFUSED when an arm has
n < 2), the paired
difference of the interleaved design, and the line that decides whether the measured evidence allows
the switch to KF4.
"""
import argparse
import glob
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA_DEFAULT = 0.05
RESAMPLES_DEFAULT = 10000
SEED_DEFAULT = 1234
NORMAL_CUTOFF = 30
ARMS = ("int6", "kf4")
SIDECARS = (".spec", ".stats", ".parity", ".agentload")
METRICS = (
    ("tok_s_c1", "tok/s at c=1", "%.1f"),
    ("tok_s_c4", "tok/s at c=4", "%.1f"),
    ("al_pooled", "acceptance length (tokens per verify step)", "%.4f"),
    ("accept_rate", "draft acceptance rate, % of drafted tokens", "%.1f"),
    ("tokens_per_step", "tokens per step from /api/stats", "%.4f"),
    ("tasks_per_hour", "goodput (solved tasks per hour)", "%.1f"),
)
BLOCKING = (("al_pooled", "acceptance length"),
            ("tokens_per_step", "tokens/step"),
            ("tok_s_c1", "tok/s at c=1"),
            ("tok_s_c4", "tok/s at c=4"),
            ("tasks_per_hour", "goodput (solved tasks per hour)"))
MUST_MEASURE = ("al_pooled", "tokens_per_step", "tok_s_c1")
CRITICAL = ("al_pooled", "tokens_per_step", "tasks_per_hour")
SPEED = ("tok_s_c1", "tok_s_c4")


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def num(value, fmt):
    if value is None:
        return "-"
    try:
        return fmt % float(value)
    except (TypeError, ValueError):
        return "-"


def fmt_p(p):
    if p is None:
        return "-"
    if p < 1.0e-4:
        return "<1e-4"
    return "%.4f" % p


def fmt_ci(ci):
    if not ci or ci[0] is None or ci[1] is None:
        return "n/a"
    return "[%+.4g, %+.4g]" % (ci[0], ci[1])


def rel_diff(diff, base):
    if diff is None or not base:
        return None
    return 100.0 * diff / base


def pct(sorted_values, q):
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


def _betacf(a, b, x):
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
    if df is None or not math.isfinite(df) or df <= 0.0 or df > 1.0e6:
        return _normal_two_sided_p(t)
    if t == 0.0:
        return 1.0
    return betainc_reg(0.5 * df, 0.5, df / (df + t * t))


def t_cdf(t, df):
    two = t_two_sided_p(t, df)
    return 1.0 - 0.5 * two if t >= 0.0 else 0.5 * two


def t_ppf(p, df):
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


def descriptive(values, alpha=ALPHA_DEFAULT):
    n = len(values)
    mean = sum(values) / n
    out = {"n": n, "mean": mean, "stdev": None, "se": None, "ci": None,
           "ci_method": "n<2: no CI", "min": min(values), "max": max(values)}
    if n < 2:
        return out
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    if n > NORMAL_CUTOFF:
        crit = norm_ppf(1.0 - 0.5 * alpha)
        method = "normal"
    else:
        crit = t_ppf(1.0 - 0.5 * alpha, n - 1)
        method = "t(df=%d)" % (n - 1)
    out.update({"stdev": sd, "se": se, "crit": crit, "ci_method": method,
                "ci": (mean - crit * se, mean + crit * se)})
    return out


def welch(a, b, alpha=ALPHA_DEFAULT):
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
        return {"mean_a": ma, "mean_b": mb, "diff": diff, "se_diff": 0.0, "t": t, "df": df,
                "p": p, "t_ci": (diff, diff), "ci_method": "degenerate (zero stdev in both arms)"}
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
    return {"mean_a": ma, "mean_b": mb, "diff": diff, "se_diff": se, "t": t, "df": df,
            "p": p, "crit": crit, "t_ci": (diff - crit * se, diff + crit * se),
            "ci_method": method}


def bootstrap_diff(a, b, resamples=RESAMPLES_DEFAULT, alpha=ALPHA_DEFAULT, seed_text="0"):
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


def paired_block(pairs_a, pairs_b, resamples=RESAMPLES_DEFAULT, alpha=ALPHA_DEFAULT, seed_text="0"):
    da = {r: v for r, v in pairs_a if r is not None}
    db = {r: v for r, v in pairs_b if r is not None}
    reps = sorted(set(da) & set(db))
    if len(reps) < 2:
        return None
    deltas = [db[r] - da[r] for r in reps]
    n = len(deltas)
    mean = sum(deltas) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in deltas) / (n - 1))
    rng = random.Random(seed_text)
    boots = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return {"n": n, "reps": reps, "mean": mean, "stdev": sd, "deltas": deltas,
            "ci": (pct(boots, 0.5 * alpha), pct(boots, 1.0 - 0.5 * alpha))}


def http_json(url, timeout=20):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return None


def docker_log(name, fallback_lines):
    try:
        r = subprocess.run(["docker", "logs", name], capture_output=True, text=True, timeout=180)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout + r.stderr, "docker logs"
    except Exception:
        pass
    return "\n".join(fallback_lines or []), "ab.py log_tail"


def ratio(text):
    if not text or "/" not in text:
        return None, None
    a, _, b = text.partition("/")
    try:
        return int(a), int(b)
    except ValueError:
        return None, None


def parse_spec_log(text):
    recs, host, cur = [], [], None
    for line in text.splitlines():
        if "[stats] SpecDecoding metrics" in line:
            cur = {"line": line.strip(),
                   "al": _float_after(line, "Mean acceptance length: ", (" ", ",")),
                   "accepted": _int_after(line, "Accepted: ", " tokens"),
                   "drafted": _int_after(line, "Drafted: ", " tokens"),
                   "rate_pct": _float_after(line, "Avg Draft acceptance rate: ", ("%", " ")),
                   "mtp_accepted": None, "mtp_drafted": None,
                   "lk_accepted": None, "lk_drafted": None, "steps": None, "gen": None}
            marker = line.find("(MTP ")
            if marker >= 0:
                tail = line[marker + 5:].rstrip().rstrip(")")
                for chunk in tail.split(", "):
                    chunk = chunk.strip()
                    if chunk.startswith("lookup "):
                        cur["lk_accepted"], cur["lk_drafted"] = ratio(chunk[7:])
                    elif chunk.endswith(" steps"):
                        try:
                            cur["steps"] = int(chunk[:-6])
                        except ValueError:
                            cur["steps"] = None
                    else:
                        cur["mtp_accepted"], cur["mtp_drafted"] = ratio(chunk)
            recs.append(cur)
            continue
        # the reply prints "[stats] SpecDecoding", then "prompt eval time" (PROMPT tokens), then
        # "eval time" (generated tokens): the request's gen count is the second line, not the first
        if cur is not None and "eval time =" in line and "prompt eval time" not in line:
            at = line.find("eval time =")
            rest = line[at + len("eval time ="):]
            first, _, second = rest.partition(" ms /")
            try:
                cur["ms"] = float(first.strip())
            except ValueError:
                cur["ms"] = None
            try:
                cur["gen"] = int(second.strip().split(" tokens")[0].strip())
            except (ValueError, IndexError):
                cur["gen"] = None
            cur = None
            continue
        if line.startswith("[hoststats]"):
            host.append(line.strip())
    return recs, host


def _float_after(text, prefix, stops=(" ", ",")):
    at = text.find(prefix)
    if at < 0:
        return None
    body = text[at + len(prefix):]
    for sep in stops:
        body = body.split(sep)[0]
    try:
        return float(body.strip().rstrip(","))
    except ValueError:
        return None


def _int_after(text, prefix, suffix):
    at = text.find(prefix)
    if at < 0:
        return None
    body = text[at + len(prefix):]
    if suffix and suffix in body:
        body = body.split(suffix)[0]
    try:
        return int(body.strip())
    except ValueError:
        return None


def summarize_spec(name, recs, host, measured, expected_tokens, source, stats):
    used = list(recs)
    aligned = False
    if measured and len(recs) >= measured:
        used = recs[-measured:]
        aligned = True
    steps = sum(r["steps"] or 0 for r in used)
    accepted = sum(r["accepted"] or 0 for r in used)
    drafted = sum(r["drafted"] or 0 for r in used)
    mtp_a = sum(r["mtp_accepted"] or 0 for r in used)
    mtp_d = sum(r["mtp_drafted"] or 0 for r in used)
    lk_a = sum(r["lk_accepted"] or 0 for r in used)
    lk_d = sum(r["lk_drafted"] or 0 for r in used)
    gen = sum(r["gen"] or 0 for r in used)
    als = [r["al"] for r in used if r["al"] is not None]
    api = (stats or {}).get("tokens_per_step")
    out = {
        "name": name,
        "stamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": source,
        "measured_requests": measured,
        "log_records": len(recs),
        "used": len(used),
        "aligned": aligned,
        "steps": steps,
        "accepted": accepted,
        "drafted": drafted,
        "mtp_accepted": mtp_a,
        "mtp_drafted": mtp_d,
        "lk_accepted": lk_a,
        "lk_drafted": lk_d,
        "gen_tokens": gen,
        "expected_tokens": expected_tokens,
        "al_mean": (sum(als) / len(als)) if als else None,
        "al_stdev": (statistics.stdev(als) if len(als) > 1 else None),
        "al_pooled": ((accepted + steps) / steps) if steps else None,
        "al_gen_per_step": (gen / steps) if steps else None,
        "accept_rate_pct": (100.0 * accepted / drafted) if drafted else None,
        "mtp_rate_pct": (100.0 * mtp_a / mtp_d) if mtp_d else None,
        "lk_rate_pct": (100.0 * lk_a / lk_d) if lk_d else None,
        "tokens_match_pct": (100.0 * gen / expected_tokens) if expected_tokens else None,
        "api_tokens_per_step": api,
        "cross_ok": None,
        "hoststats": host[-4:],
        "per_request": [{"al": r["al"], "accepted": r["accepted"], "drafted": r["drafted"],
                         "steps": r["steps"], "gen": r["gen"]} for r in used[:48]],
    }
    ap = out["al_pooled"]
    if api and ap:
        out["cross_ok"] = abs(api - ap) <= 0.05 * abs(api)
    return out


def collect_stats(url):
    raw = http_json(url + "/api/stats") if url else None
    if not raw:
        return {"error": "no /api/stats at " + (url or "?")}
    if not isinstance(raw, dict) or ("session" not in raw and "rate" not in raw):
        keys = ", ".join(sorted(raw)[:6]) if isinstance(raw, dict) else type(raw).__name__
        return {"error": "not a stats document at %s/api/stats (got: %s)" % (url, keys)}
    rate = raw.get("rate") or {}
    sess = raw.get("session") or {}
    gen = sess.get("gen_tokens") or 0
    dec = sess.get("decode_s") or 0.0
    seq = sess.get("seq_steps") or 0
    jobs = []
    for row in list(raw.get("jobs") or []) + list(raw.get("recent") or []):
        if not isinstance(row, dict):
            continue
        jobs.append({k: row.get(k) for k in ("label", "state", "gen", "prompt", "cached",
                                             "tps", "tps_now", "elapsed_s", "wait_s")})
    tps = [j["tps"] for j in jobs if isinstance(j.get("tps"), (int, float)) and j["tps"]]
    return {
        "stamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rate": {"tok_s_1": rate.get("tok_s_1"), "tok_s_10": rate.get("tok_s_10"),
                 "tok_s_60": rate.get("tok_s_60"), "step_ms": rate.get("step_ms"),
                 "tokens_per_step": rate.get("tokens_per_step")},
        "session": {"gen_tokens": gen, "decode_s": dec, "seq_steps": seq,
                    "requests": sess.get("requests"), "steps": sess.get("steps"),
                    "prompt_tokens": sess.get("prompt_tokens"),
                    "cached_tokens": sess.get("cached_tokens"),
                    "prefill_s": sess.get("prefill_s")},
        "tok_s_decode": (gen / dec) if dec else None,
        "tokens_per_step": (gen / seq) if seq else rate.get("tokens_per_step"),
        "job_tps": {"n": len(tps),
                    "median": statistics.median(tps) if tps else None,
                    "max": max(tps) if tps else None},
        "jobs": jobs[:12],
        "engine": raw.get("engine"),
        "gpus": raw.get("gpus"),
    }


def collect_parity(directory, name, ref):
    if not ref:
        return {"base": None, "cand": name, "error": "no reference run yet"}
    base = load_json(os.path.join(directory, ref + ".json"))
    cand = load_json(os.path.join(directory, name + ".json"))
    if not base or not cand:
        return {"base": ref, "cand": name, "error": "missing run JSON"}
    sys.path.insert(0, HERE)
    try:
        import parity as parity_mod
    except Exception as ex:
        return {"base": ref, "cand": name, "error": "cannot import parity.py: %r" % (ex,)}
    try:
        ta, tb = parity_mod.texts(base), parity_mod.texts(cand)
    except Exception as ex:
        return {"base": ref, "cand": name, "error": "parity texts failed: %r" % (ex,)}
    keys = sorted(set(ta) & set(tb))
    if not keys:
        return {"base": ref, "cand": name, "error": "no common request keys"}
    diffs = [k for k in keys if ta[k] != tb[k]]
    return {"base": ref, "cand": name, "same": len(keys) - len(diffs), "bad": len(diffs),
            "total": len(keys), "pct": 100.0 * (len(keys) - len(diffs)) / len(keys),
            "diff_keys": diffs[:6],
            "only_in_base": sorted(set(ta) - set(tb))[:6],
            "only_in_cand": sorted(set(tb) - set(ta))[:6],
            "missing_in_cand": len(set(ta) - set(tb)),
            "extra_in_cand": len(set(tb) - set(ta))}


def do_collect(a):
    run_json = os.path.join(a.dir, a.name + ".json")
    rec = load_json(run_json)
    if not rec:
        print("collect %s: no %s" % (a.name, run_json))
        return 2
    if not rec.get("ready", False):
        write_json(os.path.join(a.dir, a.name + ".spec.json"),
                   {"name": a.name, "error": "run not ready: %s" % (rec.get("why") or "?")})
        print("collect %s: NOT READY %s" % (a.name, (rec.get("why") or "")[:300]))
        return 1
    groups = rec.get("groups") or []
    measured = sum(len(g.get("requests") or ()) for g in groups)
    expected = 0
    for g in groups:
        for r in g.get("requests") or ():
            try:
                expected += int(r.get("out_tokens") or 0)
            except (TypeError, ValueError):
                pass
    url = a.stats_url or ("http://127.0.0.1:%d" % a.port if a.port else "")
    stats = collect_stats(url) if url else {"error": "no --stats-url/--port given"}
    text, source = docker_log("qe-w64-" + a.name, rec.get("log_tail") or [])
    recs, host = parse_spec_log(text)
    spec = summarize_spec(a.name, recs, host, measured, expected, source, stats)
    write_json(os.path.join(a.dir, a.name + ".spec.json"), spec)
    write_json(os.path.join(a.dir, a.name + ".stats.json"), stats)
    print("collect %-16s AL %s (mean %s, %d/%d reqs, %s) tok/step %s api %s acc %s%% "
          "tokens %s%% of %d%s" % (
              a.name, num(spec["al_pooled"], "%.4f"), num(spec["al_mean"], "%.4f"),
              spec["used"], spec["measured_requests"], "aligned" if spec["aligned"] else "UNA",
              num(spec["al_pooled"], "%.4f"), num(spec["api_tokens_per_step"], "%.4f"),
              num(spec["accept_rate_pct"], "%.1f"), num(spec["tokens_match_pct"], "%.1f"),
              expected, "" if spec["cross_ok"] in (None, True) else "  CROSS-CHECK FAILED"))
    parity = collect_parity(a.dir, a.name, a.ref)
    write_json(os.path.join(a.dir, a.name + ".parity.json"), parity)
    if "error" in parity:
        print("  parity: %s" % parity["error"])
    else:
        print("  parity vs %s: %d/%d identical%s" % (
            parity["base"], parity["same"], parity["total"],
            "" if not parity["bad"] else "  DIFF " + ", ".join(parity["diff_keys"][:3])))
    if not spec["aligned"]:
        print("  WARNING: the log does not cover the measured window (%d records for %d requests)"
              % (spec["log_records"], measured))
    return 0


def do_refresh_parity(a):
    if not a.ref:
        print("--refresh-parity needs --ref <name of the INT6 reference run>")
        return 2
    runs = runs_in(a.dir, a.prefix)
    if not runs:
        print("no runs in %s with prefix %r" % (a.dir, a.prefix))
        return 4
    bad = 0
    for run in runs:
        parity = collect_parity(a.dir, run["name"], a.ref)
        write_json(os.path.join(a.dir, run["name"] + ".parity.json"), parity)
        if "error" in parity:
            bad += 1
            print("%-18s parity vs %s: %s" % (run["name"], a.ref, parity["error"]))
        else:
            print("%-18s parity vs %s: %d/%d identical%s" % (
                run["name"], parity["base"], parity["same"], parity["total"],
                "" if not parity["bad"] else "  DIFF " + ", ".join(parity["diff_keys"][:3])))
    return 1 if bad else 0


def runs_in(directory, prefix):
    out = []
    for path in sorted(glob.glob(os.path.join(directory, prefix + "*.json"))):
        base = os.path.basename(path)[:-5]
        if base.endswith(SIDECARS) or base.endswith("manifest"):
            continue
        arm = None
        if base.endswith("_int6"):
            arm = "int6"
        elif base.endswith("_kf4"):
            arm = "kf4"
        if arm is None:
            continue
        rep = None
        parts = base.split("_")
        if len(parts) >= 2 and parts[-2].isdigit():
            rep = int(parts[-2])
        out.append({"name": base, "arm": arm, "rep": rep, "path": path})
    out.sort(key=lambda r: (r["arm"], r["rep"] if r["rep"] is not None else 0, r["name"]))
    return out


def run_metrics(directory, run):
    rec = load_json(run["path"])
    m = {"name": run["name"], "arm": run["arm"], "rep": run["rep"]}
    if not rec:
        m["error"] = "unreadable JSON"
        return m
    if not rec.get("ready", False):
        m["error"] = "not ready: %s" % (rec.get("why") or "?")
        return m
    by_conc = {}
    for g in rec.get("groups") or []:
        conc = g.get("concurrency")
        val = g.get("agg_tok_s")
        if conc is None or val is None:
            continue
        by_conc.setdefault(conc, []).append(val)
    for conc, vals in by_conc.items():
        m["tok_s_c%d" % conc] = sum(vals) / len(vals)
    spec = load_json(os.path.join(directory, run["name"] + ".spec.json"))
    if spec and not spec.get("error"):
        usable = bool(spec.get("aligned"))  # an unaligned log window is not a measurement
        m["al_pooled"] = spec.get("al_pooled") if usable else None
        m["al_mean"] = spec.get("al_mean") if usable else None
        m["accept_rate"] = spec.get("accept_rate_pct") if usable else None
        m["steps"] = spec.get("steps")
        m["accepted"] = spec.get("accepted")
        m["drafted"] = spec.get("drafted")
        m["mtp"] = [spec.get("mtp_accepted"), spec.get("mtp_drafted")]
        m["lk"] = [spec.get("lk_accepted"), spec.get("lk_drafted")]
        m["spec_aligned"] = spec.get("aligned")
        m["spec_cross_ok"] = spec.get("cross_ok")
    stats = load_json(os.path.join(directory, run["name"] + ".stats.json"))
    if stats and not stats.get("error"):
        m["tokens_per_step"] = stats.get("tokens_per_step")
        m["tok_s_decode"] = stats.get("tok_s_decode")
        m["tok_s_10"] = (stats.get("rate") or {}).get("tok_s_10")
        m["job_tps"] = (stats.get("job_tps") or {}).get("median")
    parity = load_json(os.path.join(directory, run["name"] + ".parity.json"))
    if parity and not parity.get("error"):
        m["parity_same"] = parity.get("same")
        m["parity_total"] = parity.get("total")
        m["parity_pct"] = parity.get("pct")
        m["parity_base"] = parity.get("base")
        m["parity_missing"] = parity.get("missing_in_cand")
    good = load_json(os.path.join(directory, run["name"] + ".agentload.json"))
    if good and not good.get("error"):
        rates = good.get("rates") or {}
        counts = good.get("counts") or {}
        m["tasks_per_hour"] = rates.get("tasks_per_hour")
        m["success_rate"] = rates.get("success_rate")
        m["check_pass_rate"] = rates.get("check_pass_rate")
        m["solved"] = counts.get("solved")
        m["tasks"] = counts.get("tasks")
        ttft = (good.get("ttft") or {}).get("p50_s")
        m["ttft_ms"] = ttft * 1000.0 if ttft else None
        m["ttcs_p95_s"] = (good.get("latency") or {}).get("ttcs_p95_s")
    return m


def arm_values(metrics, arm, key):
    out = []
    for m in metrics:
        if m["arm"] != arm:
            continue
        val = m.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        out.append((m["rep"], float(val)))
    out.sort(key=lambda p: (p[0] is None, p[0]))
    return out


def compare_block(metrics, key, alpha, resamples, seed):
    pairs_a = arm_values(metrics, "int6", key)
    pairs_b = arm_values(metrics, "kf4", key)
    va = [v for _, v in pairs_a]
    vb = [v for _, v in pairs_b]
    out = {"key": key, "n_a": len(va), "n_b": len(vb), "verdict": "REFUSED",
           "reason": "n<2 per arm: a CI over one run is not a measurement", "diff": None,
           "a": descriptive(va, alpha) if va else None,
           "b": descriptive(vb, alpha) if vb else None}
    if len(va) < 2 or len(vb) < 2:
        return out
    test = welch(va, vb, alpha)
    seed_text = "%d|%s|int6|kf4" % (seed, key)
    lo, hi = bootstrap_diff(va, vb, resamples, alpha, seed_text)
    excludes_zero = (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)
    welch_sig = test["p"] < alpha
    if not excludes_zero:
        verdict = "NO DIFFERENCE"
        reason = "the bootstrap CI of the difference includes 0"
        if welch_sig:
            reason += " (Welch p=%s is small, the bootstrap is not)" % fmt_p(test["p"])
    elif welch_sig:
        verdict = "DIFFERENT"
        reason = "the bootstrap CI excludes 0 and Welch p<%g" % alpha
    else:
        verdict = "BORDERLINE"
        reason = ("the bootstrap CI excludes 0 but Welch p=%s >= alpha=%g"
                  % (fmt_p(test["p"]), alpha))
    out.update({"verdict": verdict, "reason": reason, "test": test, "boot": [lo, hi],
                "bootstrap_seed": seed_text, "diff": test["diff"],
                "diff_rel_pct": rel_diff(test["diff"], test["mean_a"]),
                "paired": paired_block(pairs_a, pairs_b, resamples, alpha, seed_text + "|paired")})
    return out


def print_table(metrics):
    head = ("arm", "n", "tok/s c1", "tok/s c4", "AL", "acc/draft", "tok/step", "parity",
            "tasks/h")
    print()
    print("%-5s %2s  %-13s %-13s %-13s %-11s %-9s %-9s  %s" % head)
    for arm in ARMS:
        rows = [m for m in metrics if m["arm"] == arm]
        n = len([m for m in rows if m.get("tok_s_c1") is not None])
        cells = []
        for key, fmt in (("tok_s_c1", "%.1f"), ("tok_s_c4", "%.1f"), ("al_pooled", "%.3f"),
                         ("accept_rate", "%.1f"), ("tokens_per_step", "%.3f"),
                         ("parity_pct", "%.0f"), ("tasks_per_hour", "%.1f")):
            vals = [m[key] for m in rows if isinstance(m.get(key), (int, float))]
            if not vals:
                cells.append("-")
                continue
            d = descriptive([float(v) for v in vals])
            cells.append(fmt % d["mean"] if d["stdev"] is None
                         else (fmt + " +- " + fmt) % (d["mean"], d["stdev"]))
        print("%-5s %2d  %-13s %-13s %-13s %-11s %-9s %-9s  %s" % (
            arm, n, cells[0], cells[1], cells[2], cells[3], cells[4], cells[5], cells[6]))


def print_block(label, block):
    print()
    print(label)
    if not block or block["verdict"] == "REFUSED":
        print("  REFUSED - %s (n=%d vs %d)" % ((block or {}).get("reason", "not measured"),
                                               (block or {}).get("n_a", 0),
                                               (block or {}).get("n_b", 0)))
        return
    a, b = block["a"], block["b"]
    print("  int6 %8.4g +- %-7.4g (n=%d, 95%% CI [%.4g, %.4g])"
          % (a["mean"], a["stdev"] or 0.0, a["n"], a["ci"][0], a["ci"][1]))
    print("  kf4  %8.4g +- %-7.4g (n=%d, 95%% CI [%.4g, %.4g])"
          % (b["mean"], b["stdev"] or 0.0, b["n"], b["ci"][0], b["ci"][1]))
    test = block["test"]
    ptext = "p<1e-4" if test["p"] < 1.0e-4 else "p=%s" % fmt_p(test["p"])
    print("  difference %+.4g (%+.2f%%)   Welch t=%.3f df=%.2f %s"
          % (test["diff"], block["diff_rel_pct"] or 0.0, test["t"], test["df"], ptext))
    print("  bootstrap 95%% CI of the difference [%.4g, %.4g]  (%d resamples, seed=%r)"
          % (block["boot"][0], block["boot"][1], RESAMPLES_DEFAULT, block["bootstrap_seed"]))
    paired = block.get("paired")
    if paired:
        print("  paired (rep i vs rep i, n=%d): %+.4g +- %.4g  bootstrap 95%% CI %s  deltas %s"
              % (paired["n"], paired["mean"], paired["stdev"], fmt_ci(paired["ci"]),
                 ", ".join("%+.4g" % d for d in paired["deltas"])))
    print("  verdict %s - %s" % (block["verdict"], block["reason"]))


def quality_drop(metrics):
    for key, human, fmt in (("check_pass_rate", "check pass rate", "%.1f"),
                            ("success_rate", "task success rate", "%.1f")):
        va = [m[key] for m in metrics
              if m["arm"] == "int6" and isinstance(m.get(key), (int, float))]
        vb = [m[key] for m in metrics
              if m["arm"] == "kf4" and isinstance(m.get(key), (int, float))]
        if len(va) < 1 or len(vb) < 1:
            continue
        ma, mb = sum(va) / len(va), sum(vb) / len(vb)
        if mb < ma - 0.02:
            return "%s dropped from %s%% to %s%% (more than 2 pp)" % (
                human, fmt % (100.0 * ma), fmt % (100.0 * mb))
    return None


def gate(metrics, blocks, parity_note, goodput_recorded):
    for key, human in BLOCKING:
        block = blocks.get(key) or {}
        if block.get("verdict") == "DIFFERENT" and (block.get("diff") or 0.0) < 0.0:
            return "BLOCKED", "%s is DIFFERENT and lower for KF4 (%+.2f%%, bootstrap CI %s)" % (
                human, block.get("diff_rel_pct") or 0.0, fmt_ci(block.get("boot")))
    if parity_note:
        return "BLOCKED", parity_note
    drop = quality_drop(metrics)
    if drop:
        return "BLOCKED", drop
    missing = [human for key, human in BLOCKING if key in MUST_MEASURE
               and (blocks.get(key) or {}).get("verdict") == "REFUSED"]
    if missing:
        return "INCOMPLETE", "not measured: " + ", ".join(missing)
    if not goodput_recorded:
        return "OPEN", ("acceptance, speed and parity are measured, goodput is not (TASKS=0): "
                        "the quality gate stays open")
    def borderline(keys):
        return [human for key, human in BLOCKING if key in keys
                and (blocks.get(key) or {}).get("verdict") == "BORDERLINE"
                and (blocks[key].get("diff") or 0.0) < 0.0]
    open_keys = borderline(CRITICAL)
    if open_keys:
        return "OPEN", ("lower with a bootstrap CI that excludes 0 while Welch p>=alpha: "
                        + ", ".join(open_keys))
    why = ("no regression on any blocking metric (AL, tokens/step, tok/s at c=1 and c=4, "
           "goodput) and the replies are identical to INT6")
    speed = borderline(SPEED)
    if speed:
        why += ("; note: speed is borderline lower (%s): the bootstrap CI excludes 0 but "
                "Welch p>=alpha, which is not a regression and not a win" % ", ".join(speed))
    return "OK", why


def print_runs(metrics):
    print()
    print("%-18s %-4s %-3s %8s %8s %7s %6s %5s %8s" %
          ("run", "arm", "rep", "tok/s c1", "tok/s c4", "AL", "acc%", "par", "tasks/h"))
    for m in metrics:
        print("%-18s %-4s %-3s %8s %8s %7s %6s %5s %8s" % (
            m["name"], m["arm"], m["rep"] if m["rep"] is not None else "-",
            num(m.get("tok_s_c1"), "%.1f"), num(m.get("tok_s_c4"), "%.1f"),
            num(m.get("al_pooled"), "%.3f"), num(m.get("accept_rate"), "%.1f"),
            num(m.get("parity_pct"), "%.0f"), num(m.get("tasks_per_hour"), "%.0f")))


def do_summary(a):
    runs = runs_in(a.dir, a.prefix)
    if not runs:
        print("no run JSONs in %s with prefix %r (expected %s<rep>_int6.json and _kf4.json)"
              % (a.dir, a.prefix, a.prefix))
        return 4
    manifest = load_json(os.path.join(a.dir, a.prefix + "manifest.json")) or {}
    raw = [run_metrics(a.dir, run) for run in runs]
    for m in raw:
        if m.get("error"):
            print("skip %s: %s" % (m["name"], m["error"]))
    metrics = [m for m in raw if not m.get("error")]
    if not metrics:
        print("no usable run records under %s" % a.dir)
        return 4
    n_int6 = len([m for m in metrics if m["arm"] == "int6"])
    n_kf4 = len([m for m in metrics if m["arm"] == "kf4"])
    print()
    print("KF4 vs INT6  acceptance A/B   dir=%s  prefix=%s" % (a.dir, a.prefix))
    order = manifest.get("order") or []
    if isinstance(order, list):
        order = " ".join(order)
    print("runs: int6 %d, kf4 %d   alpha=%g   bootstrap=%d   order: %s"
          % (n_int6, n_kf4, a.alpha, a.resamples, order or "not recorded"))
    print_table(metrics)
    if a.verbose:
        print_runs(metrics)
    blocks = {}
    for key, label, _fmt in METRICS:
        blocks[key] = compare_block(metrics, key, a.alpha, a.resamples, a.seed)
        print_block(label, blocks[key])
    parity_note = None
    parity_rows = [m for m in metrics if m.get("parity_pct") is not None]
    if parity_rows:
        print()
        print("parity against the INT6 reference")
        for arm in ARMS:
            rows = [m for m in parity_rows if m["arm"] == arm]
            if not rows:
                continue
            same = sum(m.get("parity_same") or 0 for m in rows)
            total = sum(m.get("parity_total") or 0 for m in rows)
            print("  %-4s %d run(s), %d/%d replies identical (%.1f%%)"
                  % (arm, len(rows), same, total, 100.0 * same / total if total else 0.0))
        bad = [m for m in parity_rows if m["arm"] == "kf4"
               and ((m.get("parity_pct") or 0.0) < 100.0 or (m.get("parity_missing") or 0) > 0)]
        if bad:
            short = [m["name"] for m in bad if (m.get("parity_missing") or 0) > 0]
            parity_note = ("parity broke in %d of %d KF4 runs (%s)%s"
                           % (len(bad), n_kf4, ", ".join(m["name"] for m in bad[:4]),
                              "" if not short else "; replies absent from " + ", ".join(short[:4])))
    parity_absent = [m["name"] for m in metrics
                     if m["arm"] == "kf4" and m.get("parity_pct") is None]
    missing = []
    if not any(m.get("al_pooled") is not None for m in metrics):
        missing.append("AL sidecars (.spec.json) - run the collector")
    if not parity_rows:
        missing.append("parity sidecars (.parity.json) - run --refresh-parity --ref <int6 run>")
    elif parity_absent:
        missing.append("parity sidecar for " + ", ".join(parity_absent[:4]))
    goodput_recorded = any(m.get("tasks_per_hour") is not None for m in metrics)
    if not goodput_recorded:
        missing.append("goodput (TASKS=0) - rerun with TASKS=80 to close the quality gate")
    if missing:
        print()
        print("not recorded: " + "; ".join(missing))
    status, why = gate(metrics, blocks, parity_note, goodput_recorded)
    if parity_absent and status in ("OK", "OPEN"):
        status, why = "INCOMPLETE", ("no parity sidecar for %d KF4 run(s): %s"
                                     % (len(parity_absent), ", ".join(parity_absent[:4])))
    print()
    print("switch: %s - %s" % (status, why))
    if a.json:
        write_json(a.json, {"dir": a.dir, "prefix": a.prefix, "runs": metrics,
                            "switch": status, "reason": why,
                            "blocks": {k: {"verdict": v.get("verdict"), "reason": v.get("reason"),
                                           "diff": v.get("diff"),
                                           "diff_rel_pct": v.get("diff_rel_pct"),
                                           "boot": v.get("boot"), "paired": v.get("paired")}
                                       for k, v in blocks.items()}})
        print("wrote %s" % a.json)
    if status == "BLOCKED":
        return 1
    if status in ("INCOMPLETE", "REFUSED"):
        return 3
    return 0


def main():
    ap = argparse.ArgumentParser(
        prog="kf4_accept.py",
        description="KF4 against INT6: acceptance length, speed, parity and goodput on one bench.")
    ap.add_argument("--collect", action="store_true",
                    help="collector mode: one finished run -> spec/stats/parity sidecars")
    ap.add_argument("--refresh-parity", action="store_true", dest="refresh_parity",
                    help="rewrite every parity sidecar against --ref")
    ap.add_argument("--name", default="", help="collector mode: run name (kfa_1_kf4)")
    ap.add_argument("--dir", default=os.path.join(HERE, "results"),
                    help="directory with the run JSONs")
    ap.add_argument("--prefix", default="kfa_", help="campaign prefix of the run names")
    ap.add_argument("--port", type=int, default=0, help="collector mode: the run's HTTP port")
    ap.add_argument("--stats-url", dest="stats_url", default="",
                    help="collector mode: base URL of the metrics server, http://HOST:9393 "
                         "(/api/stats is NOT on the API port ab.py publishes on 8080)")
    ap.add_argument("--ref", default="", help="name of the INT6 reference run for parity")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--resamples", type=int, default=RESAMPLES_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--json", default="", help="write the summary as JSON here")
    ap.add_argument("--verbose", action="store_true", help="also print one line per run")
    a = ap.parse_args()
    if not 0.0 < a.alpha < 1.0:
        ap.error("--alpha must be in (0, 1)")
    if a.resamples < 100:
        ap.error("--resamples must be >= 100")
    if a.collect:
        return do_collect(a)
    if a.refresh_parity:
        return do_refresh_parity(a)
    return do_summary(a)


if __name__ == "__main__":
    sys.exit(main())
