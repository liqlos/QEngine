#!/usr/bin/env python3
"""win_metrics.py - window analytics and the collector for a live 8-agent QEngine run.

WHY
  "It did 46 tok/s" does not describe an agent window. What decides whether the
  stand holds eight agents for hours is whether every slot keeps headroom under
  its own cap, whether the pool stays inside its token budget, whether slots get
  preempted or conversations evicted, whether acceptance length holds, and
  whether the host still has RAM for the archive and the experts. This tool
  samples those numbers, appends them to a JSONL, prints them compactly, and
  renders the markdown table the docs quote.

WHAT IT READS
  stats  (default http://127.0.0.1:18093/api/stats)
    rate{tok_s_1,tok_s_10,tok_s_60,step_ms,tokens_per_step}
    jobs[]      per request: slot,prompt,cached,gen,tps,tps_now,prefill_tps,age_s
    session     cumulative: requests,gen_tokens,seq_steps,steps,prefill_tokens,
                cached_tokens,prefill_s,decode_s,energy_j,uptime_s
    engine      pool_tokens,max_context,slots[{off,cap,pos,active,used,paused}],
                conversations[],archives{ram,ram_bytes,disk,disk_bytes,pinned_bytes},
                events{grow,move,evict,pause,resume},slots_dynamic{queued,max,active}
    history[]   one point per second: {t,dec,pre,active,queued,power}
    gpus[]      per card: mem,mem_total,util,power,limit,temp,clock
    host_memory mem_total_gb,mem_available_gb,experts_gb,archive_gb,prefix_gb,
                free_above_margin_gb,ngram_gb,reduced,why,warnings,pressure{stage,
                stage_name,exhausted,some_avg10,full_avg10,swapin_mbs}
    host        prep{big,queued_small,max_inflight,wait_ms,run_ms}, outbox
    records     peak_tok_s,max_agents,longest_context
  broker (default http://127.0.0.1:8096/v1/metrics)
    latest{agents_running,leases_active,requests_active,reserved_tokens}
  log (optional, --log PATH or --log docker:NAME)
    "[hoststats] 60s: steps=.. lookup_steps=.. (4%) offered=.. accepted=.. (53%)
     rows/step=3.22 ..."   -> lookup share, accept rate, rows per step, prep wait
    "[chat] slot 0 prompt 42759 (cached 41834, prefill 1727 tok/s) | gen 972 @
     51.9 tok/s"           -> per-request decode tok/s, prefill tok/s, cache share

MODES
  collect  --out FILE.jsonl [--interval S] [--duration S | --forever]
  watch    --watch [--watch-interval S] [--out FILE.jsonl]   one line per sample
  summary  --summary [--from FILE...] [--tasks N]           tables and the verdict
  report   --from FILE... --report [--arm A ...] [--tasks N] markdown for docs
  test     --self-test                                      no network, exit 1 on failure

ACCEPTANCE LENGTH
  AL = generated tokens / sequence steps, taken from rate.tokens_per_step (the
  authoritative cumulative value). The window ratio d(gen_tokens)/d(seq_steps)
  is recorded as al_win, but the two counters move unevenly over a short sample,
  so al_win in the 2-4 range at a 3-5 s interval is noise, not a measurement.
  MTP with k=2 lands near 2.4-2.5; AL under 2.0 means the drafter is rejected.

BAD SETUP, IN ONE LINE
  any slot over 90 % of its cap (only when the slots are static, or when the
  window also evicted/preempted), sum(cap) over pool_tokens, host-backed
  experts, preemptions, queued work, an eviction rate, pressure stage 4, AL
  under 2.
  The exact numbers are TH below and docs/WIN-METRICS.md.

EXAMPLES
  win_metrics.py --out /tmp/w64_pp.jsonl --interval 5 --duration 900 --summary
  win_metrics.py --watch --out /tmp/w64_pp.jsonl --interval 5 --forever
  win_metrics.py --from /tmp/w64_pp.jsonl --summary --tasks 120
  win_metrics.py --from a.jsonl b.jsonl --arm w64-pp --arm w64-base --report
"""

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:18093/api/stats"
DEFAULT_BROKER = "http://127.0.0.1:8096/v1/metrics"
DEFAULT_INTERVAL = 5.0
DEFAULT_WATCH_INTERVAL = 5.0
FETCH_TIMEOUT = 4.0
SCHEMA = 1

T95 = (0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
       2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093,
       2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045,
       2.042)

TH = {
    "fill_hi": 90.0,
    "fill_warn": 80.0,
    "pool_hot": 0.90,
    "experts_gb": 0.05,
    "evict_pm": 1.0,
    "queue_share": 25.0,
    "queue_bad": 2,
    "pressure_bad": 4,
    "pressure_warn": 3,
    "psi_bad": 5.0,
    "psi_warn": 2.0,
    "ram_low_gb": 5.0,
    "al_min": 2.0,
    "al_warn": 2.2,
    "step_ms_max": 250.0,
}

CUM_SESSION = ("requests", "errors", "prompt_tokens", "cached_tokens",
               "prefill_tokens", "gen_tokens", "decode_s", "steps",
               "seq_steps", "prefill_s", "energy_j", "uptime_s")
CUM_EVENTS = ("grow", "move", "evict", "pause", "resume")

HOSTSTATS_RE = re.compile(r"\[hoststats\]\s+(\d+)s:\s+steps=(\d+)\s+lookup_steps=(\d+)"
                          r"\s+\(([0-9.]+)%\)\s+offered=(\d+)\s+accepted=(\d+)"
                          r"\s+\(([0-9.]+)%\)\s+rows/step=([0-9.]+)")
PREP_RE = re.compile(r"prep big=\+?(\d+) queued=(\d+) max_inflight=(\d+) wait_ms=([0-9.]+)")
CHAT_RE = re.compile(r"\[chat\] slot (\d+) prompt (\d+) \(cached (\d+), prefill ([0-9.]+)"
                     r" tok/s\) \| gen (\d+) @ ([0-9.]+) tok/s")

def fnum(x, nd=1, dash="-", unit=""):
    if x is None:
        return dash
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return dash
    return ("%." + str(nd) + "f") % float(x) + unit


def fmean(vals):
    xs = [float(v) for v in vals if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))]
    if not xs:
        return None
    return sum(xs) / len(xs)


def fsd(vals):
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def pct(vals, q):
    xs = sorted(float(v) for v in vals if isinstance(v, (int, float)))
    n = len(xs)
    if n == 0:
        return None
    if n == 1:
        return xs[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def t95(df):
    if df is None or df <= 0:
        return None
    if df < len(T95):
        return T95[int(df)]
    return 1.96


def ci95(vals):
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    if len(xs) < 2:
        return (fmean(xs), None, None)
    m, sd = fmean(xs), fsd(xs)
    t = t95(len(xs) - 1)
    return (m, sd, t * sd / math.sqrt(len(xs)))


def iso(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def hhmmss(ts):
    return time.strftime("%H:%M:%S", time.localtime(ts))


def fetch_json(url, timeout=FETCH_TIMEOUT):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def get_stats(url):
    try:
        return fetch_json(url), None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, "%s: %s" % (type(exc).__name__, exc)


def get_broker(url):
    try:
        doc = fetch_json(url)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    latest = doc.get("latest") if isinstance(doc, dict) else None
    if not isinstance(latest, dict):
        return None
    out = {}
    for k in ("agents_running", "leases_active", "requests_active", "reserved_tokens"):
        v = latest.get(k)
        out[k] = float(v) if isinstance(v, (int, float)) else None
    return out


class LogTail:
    """Last hoststats block and the last N chat lines of a server log."""

    def __init__(self, spec, tail_kb=512, max_req=200):
        self.spec = spec
        self.tail_kb = tail_kb
        self.max_req = max_req
        self.docker = spec.startswith("docker:")
        self.name = spec[7:] if self.docker else spec

    def text(self):
        if self.docker:
            try:
                proc = subprocess.run(["docker", "logs", "--tail", "400", self.name],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      timeout=5.0)
                return proc.stdout.decode("utf-8", "replace")
            except (OSError, subprocess.SubprocessError):
                return ""
        try:
            size = os.path.getsize(self.spec)
            with open(self.spec, "rb") as fh:
                fh.seek(max(0, size - self.tail_kb * 1024))
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def view(self):
        txt = self.text()
        if not txt:
            return None
        out = {}
        for line in txt.splitlines():
            m = HOSTSTATS_RE.search(line)
            if m:
                out["window_s"] = int(m.group(1))
                out["steps"] = int(m.group(2))
                out["lookup_steps"] = int(m.group(3))
                out["lookup_pct"] = float(m.group(4))
                out["offered"] = int(m.group(5))
                out["accepted"] = int(m.group(6))
                out["accepted_pct"] = float(m.group(7))
                out["rows_per_step"] = float(m.group(8))
                pm = PREP_RE.search(line)
                if pm:
                    out["prep_big"] = int(pm.group(1))
                    out["prep_queued"] = int(pm.group(2))
                    out["max_inflight"] = int(pm.group(3))
                    out["prep_wait_ms"] = float(pm.group(4))
        reqs = []
        for line in txt.splitlines():
            m = CHAT_RE.search(line)
            if m:
                reqs.append({"slot": int(m.group(1)), "prompt": int(m.group(2)),
                             "cached": int(m.group(3)), "prefill_tps": float(m.group(4)),
                             "gen": int(m.group(5)), "tps": float(m.group(6))})
        reqs = reqs[-self.max_req:]
        if reqs:
            tps = [r["tps"] for r in reqs]
            out["req_n"] = len(reqs)
            out["req_tps_mean"] = round(fmean(tps), 1)
            out["req_tps_p50"] = round(pct(tps, 0.5), 1)
            out["req_tps_p95"] = round(pct(tps, 0.95), 1)
            out["req_prefill_p50"] = round(pct([r["prefill_tps"] for r in reqs], 0.5), 0)
            out["req_gen_mean"] = round(fmean([r["gen"] for r in reqs]), 0)
            tot = sum(r["prompt"] for r in reqs)
            if tot > 0:
                out["req_cached_pct"] = round(100.0 * sum(r["cached"] for r in reqs) / tot, 1)
        return out or None

def flag_list(sample):
    out = []
    eng = sample.get("engine") or {}
    slots = eng.get("slots") or []
    hot = [x for x in slots if (x.get("fill") or 0.0) >= TH["fill_hi"]]
    if hot:
        out.append("fill_hi=" + ",".join("s%d %.1f%%" % (x["i"], x["fill"]) for x in hot))
    over = [x for x in slots if x.get("cap") and (x.get("pos") or 0) > x["cap"]]
    if over:
        out.append("fill_over=" + ",".join("s%d %d>%d" % (x["i"], x["pos"], x["cap"]) for x in over))
    pool = int(eng.get("pool_tokens") or 0)
    sum_cap = int(eng.get("sum_cap") or 0)
    if pool and sum_cap > pool:
        out.append("pool_over=cap %d > pool %d" % (sum_cap, pool))
    ctx = int(eng.get("ctx_used") or 0)
    if pool and ctx / float(pool) >= TH["pool_hot"]:
        out.append("pool_hot=%.0f%% of pool" % (100.0 * ctx / pool))
    host = sample.get("host") or {}
    experts = host.get("experts_gb")
    if experts is not None and experts >= TH["experts_gb"]:
        out.append("experts_host=%.2f GB" % experts)
    delta = sample.get("delta") or {}
    pause = delta.get("pause")
    if pause is None:
        pause = (sample.get("events") or {}).get("pause")
    if pause:
        out.append("preempt=%s" % pause)
    queued = max(int(eng.get("queued") or 0), int(sample.get("queued_max") or 0))
    if queued > 0:
        out.append("queue=%d" % queued)
    evict_pm = delta.get("evict_pm")
    if evict_pm is not None and evict_pm >= TH["evict_pm"]:
        out.append("evict=%.1f/min" % evict_pm)
    press = host.get("pressure") or {}
    stage = int(press.get("stage") or 0)
    if press.get("exhausted"):
        out.append("pressure=exhausted stage %d" % stage)
    elif stage >= TH["pressure_warn"]:
        out.append("pressure=stage %d %s" % (stage, press.get("stage_name") or ""))
    psi = press.get("psi_some")
    if psi is not None and psi >= TH["psi_warn"]:
        out.append("psi=%.1f%%" % psi)
    free = host.get("free_above_margin_gb")
    if free is not None and free < TH["ram_low_gb"]:
        out.append("ram_low=%.1f GB" % free)
    al = sample.get("al")
    if al is not None and al < TH["al_warn"]:
        out.append("al=%.2f" % al)
    broker = sample.get("broker") or {}
    active_slots = eng.get("active_slots")
    req = broker.get("requests_active")
    if req is not None and active_slots is not None and req > active_slots:
        out.append("broker_q=req %d > slots %d" % (req, active_slots))
    for warn in (host.get("warnings") or [])[:2]:
        out.append("warn=%s" % warn)
    if host.get("reduced"):
        out.append("reduced=%s" % (host.get("why") or "yes"))
    return out


def make_sample(stats, broker, prev, arm=None, tail=None, now=None, keep_s=5.0, errors=None):
    now = float(time.time() if now is None else now)
    out = {"kind": "sample", "ts": round(now, 3), "iso": iso(now), "arm": arm}
    if stats is None:
        out["stale"] = True
        out["errors"] = list(errors or ["no stats"])
        return out
    rate = stats.get("rate") or {}
    eng = stats.get("engine") or {}
    sess = stats.get("session") or {}
    dyn = eng.get("slots_dynamic") or {}
    ev = eng.get("events") or {}
    arch = eng.get("archives") or {}
    hm = stats.get("host_memory") or {}
    host = stats.get("host") or {}
    jobs = stats.get("jobs") or []
    gpus = stats.get("gpus") or []
    slots = []
    for i, s in enumerate(eng.get("slots") or []):
        cap = int(s.get("cap") or 0)
        pos = int(s.get("pos") or 0)
        slots.append({"i": i, "off": int(s.get("off") or 0), "cap": cap, "pos": pos,
                      "fill": round(100.0 * pos / cap, 1) if cap else 0.0,
                      "active": bool(s.get("active")), "paused": bool(s.get("paused")),
                      "vram": bool(s.get("vram")), "prio": s.get("prio"),
                      "jobs": 0, "tps_now": 0.0})
    by_index = dict((s["i"], s) for s in slots)
    for j in jobs:
        idx = j.get("slot")
        if isinstance(idx, int) and idx in by_index:
            by_index[idx]["jobs"] += 1
            by_index[idx]["tps_now"] += float(j.get("tps_now") or 0.0)
    for s in slots:
        s["tps_now"] = round(s["tps_now"], 2)
    ctx_used = sum(s["pos"] for s in slots)
    sum_cap = sum(s["cap"] for s in slots)
    pool = int(eng.get("pool_tokens") or 0)
    hist = stats.get("history") or []
    last_t = (prev or {}).get("last_hist_t")
    floor_t = now - float(keep_s) if last_t is None else last_t
    new_hist = [h for h in hist if isinstance(h.get("t"), (int, float)) and h["t"] > floor_t]
    buckets = [float(h.get("dec") or 0.0) for h in new_hist]
    power_buckets = [float(h.get("power") or 0.0) for h in new_hist]
    queued_buckets = [int(h.get("queued") or 0) for h in new_hist]
    hist_ts = [h["t"] for h in hist if isinstance(h.get("t"), (int, float))]
    out["last_hist_t"] = max(hist_ts) if hist_ts else last_t
    out["rate"] = {"tok_s_1": rate.get("tok_s_1"), "tok_s_10": rate.get("tok_s_10"),
                   "tok_s_60": rate.get("tok_s_60"), "step_ms": rate.get("step_ms"),
                   "tokens_per_step": rate.get("tokens_per_step")}
    out["tps_1s"] = [round(b, 1) for b in buckets]
    out["queued_max"] = max(queued_buckets) if queued_buckets else 0
    out["power_avg"] = round(fmean(power_buckets), 1) if power_buckets else None
    out["engine"] = {"pool_tokens": pool, "max_context": int(eng.get("max_context") or 0),
                    "sum_cap": sum_cap, "ctx_used": ctx_used,
                    "ctx_ratio": round(ctx_used / float(pool), 3) if pool else None,
                    "active_slots": sum(1 for s in slots if s["active"]),
                    "paused_slots": sum(1 for s in slots if s["paused"]),
                    "queued": int(dyn.get("queued") or 0), "slots_max": dyn.get("max"),
                    "slots_peak": dyn.get("peak"), "dynamic": bool(dyn.get("dynamic")),
                    "reclaims": int(dyn.get("reclaims") or 0),
                    "slots": slots}
    out["events"] = dict((k, ev.get(k)) for k in CUM_EVENTS)
    out["session"] = dict((k, sess.get(k)) for k in CUM_SESSION)
    out["gpus"] = [{"i": g.get("i"), "mem_gb": round(float(g.get("mem") or 0) / 2.0 ** 30, 2),
                    "mem_total_gb": round(float(g.get("mem_total") or 0) / 2.0 ** 30, 2),
                    "util": g.get("util"), "power": g.get("power"), "temp": g.get("temp"),
                    "clock": g.get("clock")} for g in gpus]
    powers = [float(g.get("power")) for g in gpus if isinstance(g.get("power"), (int, float))]
    utils = [float(g.get("util")) for g in gpus if isinstance(g.get("util"), (int, float))]
    out["power"] = round(sum(powers), 1) if powers else None
    out["util"] = round(fmean(utils), 1) if utils else None
    out["util_max"] = max(utils) if utils else None
    prep = host.get("prep") or {}
    press = hm.get("pressure") or {}
    out["host"] = {"mem_total_gb": hm.get("mem_total_gb"),
                   "mem_avail_gb": hm.get("mem_available_gb"),
                   "free_above_margin_gb": hm.get("free_above_margin_gb"),
                   "experts_gb": hm.get("experts_gb"),
                   "experts_est_gb": hm.get("experts_gb_estimate"),
                   "archive_gb": hm.get("archive_gb"),
                   "archive_used_gb": round(float(arch.get("ram_bytes") or 0) / 2.0 ** 30, 2),
                   "archive_convs": int(arch.get("ram") or 0),
                   "archive_disk": int(arch.get("disk") or 0),
                   "prefix_gb": hm.get("prefix_gb"), "ngram_gb": hm.get("ngram_gb"),
                   "reduced": bool(hm.get("reduced")), "why": hm.get("why") or [],
                   "warnings": (hm.get("warnings") or [])[:4],
                   "pressure": None}
    if press:
        out["host"]["pressure"] = {"on": bool(press.get("on")), "stage": press.get("stage"),
                                   "stage_name": press.get("stage_name"),
                                   "exhausted": bool(press.get("exhausted")),
                                   "psi_some": press.get("some_avg10"),
                                   "psi_full": press.get("full_avg10"),
                                   "swapin_mbs": press.get("swapin_mbs")}
    sched = stats.get("sched") or {}
    out["jobs"] = {"n": len(jobs),
                   "tps_now": round(sum(float(j.get("tps_now") or 0.0) for j in jobs), 1),
                   "prep_queued": prep.get("queued_small"), "prep_inflight": prep.get("inflight"),
                   "prep_max_inflight": prep.get("max_inflight"),
                   "prep_wait_ms": prep.get("wait_ms"), "prep_big": prep.get("big"),
                   "multi_batches": sched.get("multi_batches"),
                   "sched_pauses": sched.get("pauses")}
    out["broker"] = broker
    out["log"] = tail
    out["records"] = stats.get("records") or {}
    al_cum = None
    if sess.get("seq_steps"):
        al_cum = round(float(sess["gen_tokens"]) / float(sess["seq_steps"]), 3)
    out["al_cum"] = al_cum
    delta = None
    if prev and prev.get("session"):
        dt = now - float(prev.get("ts") or now)
        delta = {"dt_s": round(dt, 3)}
        for key in CUM_SESSION:
            a = (prev.get("session") or {}).get(key)
            b = sess.get(key)
            delta[key] = int(b) - int(a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        prev_events = prev.get("events") or {}
        for key in CUM_EVENTS:
            a = prev_events.get(key)
            b = ev.get(key)
            delta[key] = int(b) - int(a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        if dt > 0:
            for key, name in (("evict", "evict_pm"), ("pause", "pause_pm"),
                              ("move", "move_pm"), ("grow", "grow_pm"), ("resume", "resume_pm")):
                if delta.get(key) is not None:
                    delta[name] = round(60.0 * delta[key] / dt, 2)
            if delta.get("gen_tokens") is not None:
                delta["tps_win"] = round(delta["gen_tokens"] / dt, 2)
            if delta.get("seq_steps"):
                delta["al"] = round(float(delta["gen_tokens"]) / float(delta["seq_steps"]), 3)
    out["delta"] = delta
    al_rate = rate.get("tokens_per_step")
    if isinstance(al_rate, (int, float)) and al_rate <= 0:
        al_rate = None  # the server answers 0 until the first verify step: that is not AL=0
    d_al = (delta or {}).get("al")
    out["al"] = al_rate if al_rate is not None else (d_al if d_al and d_al > 0 else al_cum)
    out["al_win"] = d_al
    out["tps_win"] = (delta or {}).get("tps_win")
    out["flags"] = []
    out["flags"] = flag_list(out)
    out["errors"] = list(errors or [])
    return out

def _max(vals):
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    return max(xs) if xs else None


def _min(vals):
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    return min(xs) if xs else None


def _cum(samples, key):
    a = (samples[0].get("events") or {}).get(key) if samples else None
    b = (samples[-1].get("events") or {}).get(key) if samples else None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return int(b) - int(a)
    return None


def summarize(samples, tasks=None):
    live = [s for s in samples if not s.get("stale")]
    if not live:
        return {"window": {"samples": len(samples), "live": 0, "duration_s": 0.0},
                "verdict": {"bad": ["no_live_samples"], "warn": []}}
    first, last = live[0], live[-1]
    duration = max(0.0, float(last["ts"]) - float(first["ts"]))
    minutes = duration / 60.0
    buckets = []
    for s in live:
        buckets.extend(s.get("tps_1s") or [])
    if not buckets:
        buckets = [s.get("tps_win") for s in live if isinstance(s.get("tps_win"), (int, float))]
    al = [s.get("al") for s in live if s.get("al") is not None]
    al_win = [s.get("al_win") for s in live if isinstance(s.get("al_win"), (int, float))]
    per_step = [s["rate"]["tokens_per_step"] for s in live
                if isinstance((s.get("rate") or {}).get("tokens_per_step"), (int, float))
                and (s.get("rate") or {}).get("tokens_per_step") > 0]
    step_ms = [s["rate"]["step_ms"] for s in live
               if isinstance((s.get("rate") or {}).get("step_ms"), (int, float))]
    ctx = [s["engine"]["ctx_used"] for s in live]
    ratio = [s["engine"]["ctx_ratio"] for s in live if s["engine"]["ctx_ratio"] is not None]
    pool = _max([s["engine"]["pool_tokens"] for s in live])
    sum_cap = _max([s["engine"]["sum_cap"] for s in live])
    per_slot = {}
    for s in live:
        for sl in s["engine"]["slots"]:
            d = per_slot.setdefault(sl["i"], {"off": sl["off"], "cap": 0, "pos": 0, "fill": [],
                                             "fill_max": 0.0, "tps": [], "active": 0,
                                             "paused": 0, "n": 0})
            d["n"] += 1
            d["cap"] = max(d["cap"], sl["cap"])
            d["pos"] = max(d["pos"], sl["pos"])
            d["fill"].append(sl["fill"])
            d["fill_max"] = max(d["fill_max"], sl["fill"])
            d["tps"].append(sl["tps_now"])
            d["active"] += 1 if sl["active"] else 0
            d["paused"] += 1 if sl["paused"] else 0
    slots = []
    for i in sorted(per_slot):
        d = per_slot[i]
        slots.append({"i": i, "off": d["off"], "cap": d["cap"], "pos": d["pos"],
                      "fill_mean": fmean(d["fill"]), "fill_max": d["fill_max"],
                      "tps_mean": fmean(d["tps"]),
                      "active_pct": 100.0 * d["active"] / d["n"],
                      "paused_pct": 100.0 * d["paused"] / d["n"]})
    queued = [max(int(s["engine"].get("queued") or 0), int(s.get("queued_max") or 0)) for s in live]
    active_slots = [int(s["engine"]["active_slots"]) for s in live]
    broker = [s.get("broker") for s in live if isinstance(s.get("broker"), dict)]
    evict = _cum(live, "evict")
    pause = _cum(live, "pause")
    move = _cum(live, "move")
    grow = _cum(live, "grow")
    resume = _cum(live, "resume")
    powers = [s["power"] for s in live if s.get("power") is not None]
    utils = [s["util"] for s in live if s.get("util") is not None]
    per_gpu = {}
    for s in live:
        for g in s.get("gpus") or []:
            per_gpu.setdefault(g["i"], []).append(g.get("util"))
    hosts = [s["host"] for s in live]
    pressures = [h["pressure"] for h in hosts if h.get("pressure")]
    flag_counts = {}
    flag_examples = {}
    for s in live:
        for text in s.get("flags") or []:
            key = text.split("=", 1)[0]
            flag_counts[key] = flag_counts.get(key, 0) + 1
            flag_examples.setdefault(key, text)
    out = {
        "window": {"samples": len(samples), "live": len(live),
                   "stale": len(samples) - len(live),
                   "duration_s": round(duration, 1), "first": first.get("iso"),
                   "last": last.get("iso"),
                   "interval_s": round(duration / (len(live) - 1), 2) if len(live) > 1 else None},
        "tps": {"mean": fmean(buckets), "p50": pct(buckets, 0.5), "p95": pct(buckets, 0.95),
                "min": _min(buckets), "max": _max(buckets), "buckets": len(buckets),
                "rate10": fmean([(s.get("rate") or {}).get("tok_s_10") for s in live]),
                "rate60": fmean([(s.get("rate") or {}).get("tok_s_60") for s in live]),
                "tps_win": fmean([s.get("tps_win") for s in live])},
        "step": {"tokens_per_step": fmean(per_step), "tokens_per_step_p50": pct(per_step, 0.5),
                 "tokens_per_step_p95": pct(per_step, 0.95),
                 "al": fmean(al), "al_p50": pct(al, 0.5), "al_cum": last.get("al_cum"),
                 "al_win": fmean(al_win),
                 "step_ms": fmean(step_ms)},
        "ctx": {"used_mean": fmean(ctx), "used_max": _max(ctx), "pool": pool,
                "sum_cap": sum_cap, "ratio_mean": fmean(ratio), "ratio_max": _max(ratio),
                "overcommit": bool(pool and sum_cap and sum_cap > pool)},
        "slots": slots,
        "engine": {"dynamic": any(s["engine"].get("dynamic") for s in live),
                   "slots_max": _max([s["engine"].get("slots_max") for s in live]),
                   "reclaims": _max([s["engine"].get("reclaims") for s in live])},
        "queue": {"active_mean": fmean(active_slots), "active_max": _max(active_slots),
                  "queued_mean": fmean(queued), "queued_max": _max(queued),
                  "queued_share": 100.0 * sum(1 for q in queued if q > 0) / len(queued),
                  "broker_req_mean": fmean([b.get("requests_active") for b in broker]),
                  "broker_req_max": _max([b.get("requests_active") for b in broker]),
                  "agents_mean": fmean([b.get("agents_running") for b in broker]),
                  "agents_max": _max([b.get("agents_running") for b in broker]),
                  "leases_max": _max([b.get("leases_active") for b in broker]),
                  "broker_samples": len(broker)},
        "churn": {"evict": evict, "pause": pause, "move": move, "grow": grow, "resume": resume,
                  "evict_pm": round(evict / minutes, 2) if evict is not None and minutes > 0 else None,
                  "pause_pm": round(pause / minutes, 2) if pause is not None and minutes > 0 else None,
                  "move_pm": round(move / minutes, 2) if move is not None and minutes > 0 else None,
                  "grow_pm": round(grow / minutes, 2) if grow is not None and minutes > 0 else None,
                  "reclaims": _max([s["engine"].get("reclaims") for s in live])},
        "power": {"w_mean": fmean(powers), "w_max": _max(powers),
                  "util_mean": fmean(utils), "util_max": _max(utils),
                  "per_gpu": dict((k, fmean(v)) for k, v in sorted(per_gpu.items()))},
        "host": {"ram_avail_mean": fmean([h.get("mem_avail_gb") for h in hosts]),
                 "ram_avail_min": _min([h.get("mem_avail_gb") for h in hosts]),
                 "mem_total_gb": _max([h.get("mem_total_gb") for h in hosts]),
                 "free_margin_min": _min([h.get("free_above_margin_gb") for h in hosts]),
                 "experts_gb": _max([h.get("experts_gb") for h in hosts]),
                 "archive_gb": _max([h.get("archive_gb") for h in hosts]),
                 "archive_used_gb": _max([h.get("archive_used_gb") for h in hosts]),
                 "archive_convs": _max([h.get("archive_convs") for h in hosts]),
                 "archive_disk": _max([h.get("archive_disk") for h in hosts]),
                 "prefix_gb": _max([h.get("prefix_gb") for h in hosts]),
                 "ngram_gb": _max([h.get("ngram_gb") for h in hosts]),
                 "pressure_share": 100.0 * sum(1 for p in pressures if p.get("on")) / len(pressures)
                                   if pressures else None,
                 "stage_max": _max([p.get("stage") for p in pressures]),
                 "stage_name": max(pressures, key=lambda p: p.get("stage") or 0).get("stage_name")
                                if pressures else None,
                 "exhausted_any": any(p.get("exhausted") for p in pressures),
                 "psi_max": _max([p.get("psi_some") for p in pressures]),
                 "swapin_max": _max([p.get("swapin_mbs") for p in pressures]),
                 "reduced_share": 100.0 * sum(1 for h in hosts if h.get("reduced")) / len(hosts),
                 "warnings": sorted(set(w for h in hosts for w in (h.get("warnings") or [])))[:6]},
        "flags": {"counts": flag_counts,
                  "share": dict((k, 100.0 * v / len(live)) for k, v in flag_counts.items()),
                  "examples": flag_examples},
        "records": last.get("records") or {},
    }
    if tasks is not None:
        out["tasks"] = {"n": tasks, "per_h": round(tasks / (minutes / 60.0), 1) if minutes > 0 else None}
    out["verdict"] = judge(out)
    return out


def judge(summary):
    bad, warn = [], []
    slots = summary.get("slots") or []
    churn = summary.get("churn") or {}
    engine = summary.get("engine") or {}
    dynamic = bool(engine.get("dynamic"))
    stressed = bool(churn.get("evict")) or bool(churn.get("pause")) or bool(engine.get("reclaims"))
    fill_max = _max([s["fill_max"] for s in slots])
    if fill_max is not None and fill_max >= TH["fill_hi"]:
        worst = max(slots, key=lambda s: s["fill_max"])
        if dynamic and not stressed:
            warn.append("slot_fill s%d %.1f%% (dynamic slots, cap tracks the conversation)"
                        % (worst["i"], fill_max))
        else:
            bad.append("slot_fill s%d %.1f%% >= %.0f%%" % (worst["i"], fill_max, TH["fill_hi"]))
    elif fill_max is not None and fill_max >= TH["fill_warn"]:
        warn.append("slot_fill max %.1f%%" % fill_max)
    ctx = summary.get("ctx") or {}
    if ctx.get("overcommit"):
        bad.append("pool_overcommit sum(cap) %s > pool %s" % (ctx.get("sum_cap"), ctx.get("pool")))
    if ctx.get("ratio_max") is not None and ctx["ratio_max"] >= TH["pool_hot"]:
        warn.append("pool_hot %.0f%% of pool" % (100.0 * ctx["ratio_max"]))
    host = summary.get("host") or {}
    if host.get("experts_gb") is not None and host["experts_gb"] >= TH["experts_gb"]:
        bad.append("experts_host %.2f GB" % host["experts_gb"])
    if churn.get("pause"):
        bad.append("preemptions %d" % churn["pause"])
    if churn.get("evict_pm") is not None and churn["evict_pm"] >= TH["evict_pm"]:
        bad.append("evictions %.1f/min" % churn["evict_pm"])
    queue = summary.get("queue") or {}
    queued_max = queue.get("queued_max") or 0
    if queued_max >= TH["queue_bad"] or (queue.get("queued_share") or 0.0) > TH["queue_share"]:
        bad.append("queue max %d, %.0f%% of samples" % (queued_max, queue.get("queued_share") or 0.0))
    elif queued_max > 0:
        warn.append("queue max %d (%.0f%% of samples)" % (queued_max, queue.get("queued_share") or 0.0))
    if host.get("exhausted_any"):
        bad.append("memory_pressure exhausted (stage %d %s)" % (int(host.get("stage_max") or 0), host.get("stage_name")))
    elif host.get("stage_max") is not None and host["stage_max"] >= TH["pressure_bad"]:
        bad.append("memory_pressure stage %d %s" % (int(host["stage_max"]), host.get("stage_name")))
    elif host.get("stage_max") is not None and host["stage_max"] >= TH["pressure_warn"]:
        warn.append("memory_pressure stage %d %s" % (int(host["stage_max"]), host.get("stage_name")))
    if host.get("psi_max") is not None and host["psi_max"] >= TH["psi_bad"]:
        bad.append("psi %.1f%%" % host["psi_max"])
    elif host.get("psi_max") is not None and host["psi_max"] >= TH["psi_warn"]:
        warn.append("psi %.1f%%" % host["psi_max"])
    if host.get("free_margin_min") is not None and host["free_margin_min"] < TH["ram_low_gb"]:
        bad.append("host_ram %.1f GB above margin" % host["free_margin_min"])
    step = summary.get("step") or {}
    al = step.get("tokens_per_step") if step.get("tokens_per_step") is not None else step.get("al")
    if al is not None and al < TH["al_min"]:
        bad.append("acceptance_length %.2f < %.1f" % (al, TH["al_min"]))
    elif al is not None and al < TH["al_warn"]:
        warn.append("acceptance_length %.2f" % al)
    if step.get("step_ms") is not None and step["step_ms"] > TH["step_ms_max"]:
        warn.append("step_ms %.0f" % step["step_ms"])
    if queue.get("broker_req_max") is not None and queue.get("active_max") is not None:
        if queue["broker_req_max"] > queue["active_max"]:
            bad.append("broker_queue req %d > slots %d" % (queue["broker_req_max"], queue["active_max"]))
    if host.get("warnings"):
        warn.append("warnings: " + "; ".join(host["warnings"])[:120])
    window = summary.get("window") or {}
    if window.get("live") and window.get("stale"):
        share = 100.0 * window["stale"] / float(window["live"] + window["stale"])
        if share > 5.0:
            warn.append("collector gaps %.0f%% of samples" % share)
    return {"bad": bad, "warn": warn, "ok": not bad}

def gnum(x):
    if x is None:
        return "-"
    v = float(x)
    if abs(v) >= 1.0e6:
        return "%.2fM" % (v / 1.0e6)
    if abs(v) >= 1.0e4:
        return "%.0fk" % (v / 1.0e3)
    return "%.0f" % v


def print_summary(summary, tasks=None, stream=None):
    w = (stream or sys.stdout).write
    win = summary.get("window") or {}
    tps = summary.get("tps") or {}
    step = summary.get("step") or {}
    ctx = summary.get("ctx") or {}
    queue = summary.get("queue") or {}
    churn = summary.get("churn") or {}
    power = summary.get("power") or {}
    host = summary.get("host") or {}
    w("window       %s .. %s  %.0f s  %d live / %d stale samples%s\n" % (
      win.get("first") or "-", win.get("last") or "-", win.get("duration_s") or 0.0,
      win.get("live") or 0, win.get("stale") or 0,
      ("  @%s s" % fnum(win.get("interval_s"), 1)) if win.get("interval_s") else ""))
    w("tps          mean %s  p50 %s  p95 %s  (%d 1s buckets)   rate10 %s  rate60 %s  win %s\n" % (
      fnum(tps.get("mean")), fnum(tps.get("p50")), fnum(tps.get("p95")),
      tps.get("buckets") or 0, fnum(tps.get("rate10")), fnum(tps.get("rate60")),
      fnum(tps.get("tps_win"))))
    w("step         tokens/step %s (p50 %s, p95 %s)   al_cum %s   al_win %s   %s ms/step\n" % (
      fnum(step.get("tokens_per_step"), 3), fnum(step.get("tokens_per_step_p50"), 3),
      fnum(step.get("tokens_per_step_p95"), 3), fnum(step.get("al_cum"), 3),
      fnum(step.get("al_win"), 3), fnum(step.get("step_ms"))))
    ratio = ctx.get("ratio_mean")
    w("ctx          %s/%s used (mean), max %s   cap sum %s   overcommit %s\n" % (
      gnum(ctx.get("used_mean")), gnum(ctx.get("pool")), gnum(ctx.get("used_max")),
      gnum(ctx.get("sum_cap")), "YES" if ctx.get("overcommit") else "no"))
    slots = summary.get("slots") or []
    if slots:
        w("slots         #     off      cap      pos     fill   fillmax   tps_now   act%   paused%\n")
        for s in slots:
            w("             s%-2d %7s %8s %8s %7s %8s %9s %5s %8s\n" % (
              s["i"], gnum(s["off"]), gnum(s["cap"]), gnum(s["pos"]),
              fnum(s["fill_mean"]) + "%", fnum(s["fill_max"]) + "%", fnum(s["tps_mean"]),
              fnum(s["active_pct"], 0), fnum(s["paused_pct"], 0)))
    w("queue        active %s max %s   queued mean %s max %s (%s%% of samples)   broker req %s max %s\n" % (
      fnum(queue.get("active_mean")), fnum(queue.get("active_max")),
      fnum(queue.get("queued_mean")), fnum(queue.get("queued_max")),
      fnum(queue.get("queued_share"), 1), fnum(queue.get("broker_req_mean")),
      fnum(queue.get("broker_req_max"))))
    w("broker       agents %s max %s   leases %s\n" % (
      fnum(queue.get("agents_mean")), fnum(queue.get("agents_max")),
      fnum(queue.get("leases_max"))))
    w("churn        evict %s (%s/min)   pause %s   resume %s   move %s (%s/min)   grow %s (%s/min)\n" % (
      churn.get("evict", "-"), fnum(churn.get("evict_pm"), 2), churn.get("pause", "-"),
      churn.get("resume", "-"), churn.get("move", "-"), fnum(churn.get("move_pm"), 1),
      churn.get("grow", "-"), fnum(churn.get("grow_pm"), 1)))
    w("power        %s W mean, %s W max   util %s%% mean, %s%% max%s\n" % (
      fnum(power.get("w_mean")), fnum(power.get("w_max")), fnum(power.get("util_mean")),
      fnum(power.get("util_max")),
      ("  per gpu " + "/".join("%s%%" % fnum(v, 0) for _, v in sorted((power.get("per_gpu") or {}).items())))
      if power.get("per_gpu") else ""))
    w("host ram     %s GB free mean, %s GB min of %s   above margin %s GB min\n" % (
      fnum(host.get("ram_avail_mean")), fnum(host.get("ram_avail_min")),
      fnum(host.get("mem_total_gb")), fnum(host.get("free_margin_min"))))
    w("host mem     experts %s GB   archive %s GB budget, %s GB used, %s convs, %s on disk\n" % (
      fnum(host.get("experts_gb"), 2), fnum(host.get("archive_gb")),
      fnum(host.get("archive_used_gb"), 2), gnum(host.get("archive_convs")),
      gnum(host.get("archive_disk"))))
    w("pressure     on in %s%% of samples   stage max %s (%s)   exhausted %s   psi %s%% max   swap-in %s MB/s\n" % (
      fnum(host.get("pressure_share"), 0), gnum(host.get("stage_max")), host.get("stage_name") or "-",
      "YES" if host.get("exhausted_any") else "no", fnum(host.get("psi_max"), 1),
      fnum(host.get("swapin_max"), 2)))
    flags = (summary.get("flags") or {})
    if flags.get("counts"):
        share = flags.get("share") or {}
        w("flags        " + "   ".join("%s %d%% (%s)" % (k, int(share.get(k, 0)),
                                                    flags["examples"].get(k, ""))
                                       for k, _ in sorted(flags["counts"].items(),
                                                          key=lambda kv: -kv[1])) + "\n")
    if summary.get("tasks"):
        tk = summary["tasks"]
        w("tasks        %s tasks in %.1f min -> %s tasks/h\n" % (
          tk.get("n"), (win.get("duration_s") or 0.0) / 60.0, fnum(tk.get("per_h"))))
    verdict = summary.get("verdict") or {}
    if verdict.get("ok"):
        w("verdict      OK: no bad-setup threshold crossed%s\n" %
          ("" if not verdict.get("warn") else "   warn: " + "; ".join(verdict["warn"])))
    else:
        w("verdict      BAD SETUP: " + "; ".join(verdict.get("bad") or []) + "\n")
        if verdict.get("warn"):
            w("             warn: " + "; ".join(verdict["warn"]) + "\n")


def watch_line(sample, t0=None):
    if sample.get("stale"):
        return "%s  STALE  %s" % (hhmmss(sample.get("ts") or time.time()),
                                  "; ".join(sample.get("errors") or [])[:160])
    rate = sample.get("rate") or {}
    eng = sample.get("engine") or {}
    host = sample.get("host") or {}
    press = host.get("pressure") or {}
    slots = eng.get("slots") or []
    fill = "/".join("%.0f" % (s.get("fill") or 0.0) for s in slots)
    delta = sample.get("delta") or {}
    ev = delta.get("evict")
    mv = delta.get("move")
    pz = delta.get("pause")
    def sgn(v):
        return "-" if v is None else ("%+d" % int(v))
    line = ("%s tps %s/%s/%s al %s | ctx %s/%s %s%% cap %s | %d/%s slots fill %s%% | q%d a%d | "
            "ev %s mv %s pz %s | gpu %sW u%s | ram %sG arch %sG exp %sG | st%s psi%s") % (
        hhmmss(sample.get("ts") or time.time()),
        fnum(rate.get("tok_s_1"), 0), fnum(rate.get("tok_s_10"), 0), fnum(rate.get("tok_s_60"), 0),
        fnum(sample.get("al"), 2),
        gnum(eng.get("ctx_used")), gnum(eng.get("pool_tokens")),
        fnum(100.0 * (eng.get("ctx_ratio") or 0.0), 0), gnum(eng.get("sum_cap")),
        eng.get("active_slots") or 0, eng.get("slots_max") or "-", fill,
        max(int(eng.get("queued") or 0), int(sample.get("queued_max") or 0)),
        eng.get("active_slots") or 0, sgn(ev), sgn(mv), sgn(pz),
        fnum(sample.get("power"), 0),
        "/".join(fnum(g.get("util"), 0) for g in (sample.get("gpus") or [])),
        fnum(host.get("mem_avail_gb")), fnum(host.get("archive_gb")),
        fnum(host.get("experts_gb"), 1), press.get("stage", "-"),
        fnum(press.get("psi_some"), 1))
    keys = [f.split("=", 1)[0] for f in (sample.get("flags") or [])]
    if keys:
        line += " | " + " ".join("!" + k for k in keys)
    return line

def load_jsonl(path):
    meta, samples, bad = {}, [], 0
    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError:
        return {}, [], -1
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                continue
            kind = rec.get("kind")
            if kind == "meta":
                meta = rec
            elif kind in (None, "sample"):
                samples.append(rec)
            else:
                bad += 1
    return meta, samples, bad


def expand_paths(items):
    out = []
    for item in items:
        hits = sorted(glob.glob(item)) if any(c in item for c in "*?[") else [item]
        out.extend(hits or [item])
    return out


ARM_METRICS = ("tps_mean", "tps_p50", "tps_p95", "al", "fill_max", "ctx_max",
               "evict_pm", "pause_pm", "queued_max", "tasks_per_h", "power_mean",
               "ram_min", "experts_gb")


def file_agg(meta, samples, tasks=None):
    s = summarize(samples, tasks=tasks)
    slots = s.get("slots") or []
    return {"arm": meta.get("arm"), "build": meta.get("build"), "version": meta.get("version"),
            "path": meta.get("path"), "live": s["window"]["live"],
            "stale": s["window"]["stale"], "samples": s["window"]["samples"],
            "window_s": s["window"]["duration_s"],
            "tps_mean": s["tps"]["mean"], "tps_p50": s["tps"]["p50"], "tps_p95": s["tps"]["p95"],
            "al": s["step"]["al"], "al_cum": s["step"]["al_cum"], "step_ms": s["step"]["step_ms"],
            "fill_max": _max([x["fill_max"] for x in slots]),
            "fill_by_slot": dict((x["i"], x["fill_max"]) for x in slots),
            "ctx_max": s["ctx"]["used_max"], "pool": s["ctx"]["pool"],
            "overcommit": s["ctx"]["overcommit"],
            "evict": s["churn"]["evict"], "evict_pm": s["churn"]["evict_pm"],
            "pause": s["churn"]["pause"], "pause_pm": s["churn"]["pause_pm"],
            "queued_share": s["queue"]["queued_share"], "queued_max": s["queue"]["queued_max"],
            "active_max": s["queue"]["active_max"], "broker_req_max": s["queue"]["broker_req_max"],
            "agents_max": s["queue"]["agents_max"],
            "power_mean": s["power"]["w_mean"], "util_mean": s["power"]["util_mean"],
            "ram_min": s["host"]["ram_avail_min"], "experts_gb": s["host"]["experts_gb"],
            "stage_max": s["host"]["stage_max"], "psi_max": s["host"]["psi_max"],
            "arch_gb": s["host"]["archive_used_gb"],
            "tasks_per_h": (s.get("tasks") or {}).get("per_h"),
            "flags": s["flags"]["share"], "verdict": s["verdict"]}


def arm_agg(name, runs):
    out = {"arm": name, "runs": len(runs),
           "builds": sorted(set(r["build"] for r in runs if r.get("build"))),
           "window_s": sum((r.get("window_s") or 0.0) for r in runs),
           "flags": {}, "verdict": {"bad": [], "warn": []},
           "fill_by_slot": {}}
    for metric in ARM_METRICS:
        vals = [r.get(metric) for r in runs]
        m, sd, half = ci95(vals)
        out[metric] = {"mean": m, "sd": sd, "ci": half,
                       "n": len([v for v in vals if isinstance(v, (int, float))])}
    for run in runs:
        for key, value in (run.get("flags") or {}).items():
            out["flags"].setdefault(key, []).append(value)
        for idx, fill in (run.get("fill_by_slot") or {}).items():
            out["fill_by_slot"].setdefault(idx, []).append(fill)
        for msg in run["verdict"].get("bad") or []:
            out["verdict"]["bad"].append(msg)
        for msg in run["verdict"].get("warn") or []:
            out["verdict"]["warn"].append(msg)
    out["flags"] = dict((k, fmean(v)) for k, v in out["flags"].items())
    out["fill_by_slot"] = dict((k, _max(v)) for k, v in out["fill_by_slot"].items())
    out["verdict"]["bad"] = sorted(set(out["verdict"]["bad"]))
    out["verdict"]["warn"] = sorted(set(out["verdict"]["warn"]))
    out["verdict"]["runs_bad"] = len([r for r in runs if not r["verdict"].get("ok")])
    out["verdict"]["ok"] = out["verdict"]["runs_bad"] == 0
    out["verdict"]["n_runs"] = len(runs)
    return out


def cell(stat, nd=1, unit=""):
    if not stat or stat.get("mean") is None:
        return "-"
    text = ("%." + str(nd) + "f") % stat["mean"]
    if stat.get("n", 0) >= 2 and stat.get("sd") is not None:
        text += " +/- " + (("%." + str(nd) + "f") % stat["sd"])
        if stat.get("ci") is not None:
            text += " (%.2f)" % stat["ci"]
    return text + unit


def minutes_text(seconds):
    if not seconds:
        return "-"
    if seconds < 90:
        return "%.0f s" % seconds
    return "%.0f min" % (seconds / 60.0)


def render_report(arms, tasks=None, title=None):
    lines = []
    lines.append("## " + (title or "Window metrics"))
    lines.append("")
    if arms:
        lines.append("unit = one run; tps = mean of the 1 s `history.dec` buckets; "
                     "AL = rate.tokens_per_step (generated tokens / sequence steps). "
                     "Cells are mean +/- sd over runs, with the 95 % CI half-width in brackets.")
        lines.append("fill max % is pos/cap per slot; with dynamic slots the cap tracks the "
                     "conversation, so read evict/pause/queue for stress, not fill alone.")
        lines.append("")
    head = ("| arm | runs | window | tok/s mean | p50 | p95 | AL | fill max % | evict/min | "
            "pause/min | q max | tasks/h | verdict |")
    lines.append(head)
    lines.append("|" + "---|" * 13)
    for arm in arms:
        verdict = arm["verdict"]
        mark = "OK" if verdict["ok"] else "BAD %d/%d" % (verdict["runs_bad"], verdict["n_runs"])
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                     arm["arm"], arm["runs"], minutes_text(arm["window_s"]),
                     cell(arm["tps_mean"]), cell(arm["tps_p50"]), cell(arm["tps_p95"]),
                     cell(arm["al"], 2), cell(arm["fill_max"], 1),
                     cell(arm["evict_pm"], 2), cell(arm["pause_pm"], 2),
                     cell(arm["queued_max"], 0), cell(arm["tasks_per_h"], 0), mark))
    lines.append("")
    slots = sorted(set(i for arm in arms for i in (arm.get("fill_by_slot") or {})))
    if slots:
        lines.append("slot fill, max % of cap:")
        lines.append("")
        lines.append("| arm | " + " | ".join("s%d" % i for i in slots) + " |")
        lines.append("|" + "---|" * (len(slots) + 1))
        for arm in arms:
            lines.append("| %s | %s |" % (arm["arm"], " | ".join(
                (("%.1f" % arm["fill_by_slot"][i]) if i in arm.get("fill_by_slot", {}) and
                 arm["fill_by_slot"][i] is not None else "-") for i in slots)))
        lines.append("")
    keys = sorted(set(k for arm in arms for k in (arm.get("flags") or {})))
    if keys:
        lines.append("share of samples with a flag:")
        lines.append("")
        lines.append("| flag | " + " | ".join(arm["arm"] for arm in arms) + " |")
        lines.append("|" + "---|" * (len(arms) + 1))
        for key in keys:
            cells = []
            for arm in arms:
                v = (arm.get("flags") or {}).get(key)
                cells.append("%.0f%%" % v if v is not None else "-")
            lines.append("| %s | %s |" % (key, " | ".join(cells)))
        lines.append("")
    for arm in arms:
        if arm["verdict"]["bad"]:
            lines.append("- **%s**: BAD - %s" % (arm["arm"], "; ".join(arm["verdict"]["bad"])))
        elif arm["verdict"]["warn"]:
            lines.append("- **%s**: OK, warn - %s" % (arm["arm"], "; ".join(arm["verdict"]["warn"])))
        else:
            lines.append("- **%s**: OK" % arm["arm"])
    builds = sorted(set(b for arm in arms for b in arm["builds"]))
    if builds:
        lines.append("")
        lines.append("builds: " + ", ".join(builds))
    return "\n".join(lines)

def group_files(src, arms):
    names, files = [], []
    for i, path in enumerate(src):
        meta, samples, bad = load_jsonl(path)
        if not samples:
            print("[win_metrics] no samples in %s" % path, file=sys.stderr)
            continue
        if arms and len(arms) == len(src):
            name = arms[i]
        elif arms:
            name = arms[0]
        else:
            name = meta.get("arm") or os.path.basename(path).rsplit(".", 1)[0]
        if bad:
            print("[win_metrics] %d unreadable lines in %s" % (bad, path), file=sys.stderr)
        files.append((name, meta, samples, path))
        if name not in names:
            names.append(name)
    groups = []
    for name in names:
        runs = [(meta, samples) for (n, meta, samples, path) in files if n == name]
        groups.append((name, runs))
    return groups


def run_report(args, src):
    groups = group_files(src, args.arm)
    if not groups:
        return 3
    arms = []
    for name, runs in groups:
        per_run = (float(args.tasks) / len(runs)) if args.tasks is not None else None
        arms.append(arm_agg(name, [file_agg(meta, samples, tasks=per_run)
                                   for meta, samples in runs]))
    print(render_report(arms, tasks=args.tasks, title=args.title))
    return 0


def run_files_summary(args, src):
    groups = group_files(src, args.arm)
    if not groups:
        return 3
    dumped = []
    for name, runs in groups:
        per_run = (float(args.tasks) / len(runs)) if args.tasks is not None else None
        if len(groups) > 1 or len(runs) > 1:
            print("arm: %s   runs: %d" % (name, len(runs)))
        aggs = []
        for meta, samples in runs:
            summary = summarize(samples, tasks=per_run)
            aggs.append(file_agg(meta, samples, tasks=per_run))
            if not args.json:
                print("file: %s   build %s   %d samples" % (
                      meta.get("path") or "?", meta.get("build") or "?",
                      summary["window"]["samples"]))
                print_summary(summary)
                print("")
            dumped.append({"arm": name, "file": meta.get("path"), "summary": summary})
        if len(runs) > 1 and not args.json:
            arm = arm_agg(name, aggs)
            print("arm mean: %s  runs %d  tps %s  al %s  fill max %s  evict/min %s  tasks/h %s" % (
                  name, arm["runs"], cell(arm["tps_mean"]), cell(arm["al"], 2),
                  cell(arm["fill_max"], 1), cell(arm["evict_pm"], 2),
                  cell(arm["tasks_per_h"], 0)))
            if arm["verdict"]["bad"]:
                print("arm verdict: BAD - " + "; ".join(arm["verdict"]["bad"]))
            print("")
    if args.json:
        print(json.dumps(dumped, indent=1, default=str))
    return 0


def _syn(gen, seq, evict, pause, hist, fill=(90000, 50000), experts=1.03, stage=3, psi=1.97,
         queued=0, requests=1):
    slots = [{"off": 0, "cap": 100000, "pos": fill[0], "active": True, "used": 1800,
              "prio": 2, "paused": False, "vram": False},
             {"off": 200000, "cap": 100000, "pos": fill[1], "active": True, "used": 1800,
              "prio": 2, "paused": False, "vram": False}]
    return {
        "rate": {"tok_s_1": 20.0, "tok_s_10": 30.0, "tok_s_60": 40.0, "step_ms": 85.0,
                 "tokens_per_step": 2.5},
        "jobs": [{"slot": 0, "tps_now": 12.0, "tps": 40.0},
                 {"slot": 1, "tps_now": 8.0, "tps": 20.0}],
        "session": {"requests": requests, "errors": 0, "prompt_tokens": 20000,
                    "cached_tokens": 18000, "prefill_tokens": 2000, "gen_tokens": gen,
                    "decode_s": 100, "steps": 400, "seq_steps": seq, "prefill_s": 2.0,
                    "energy_j": 1000.0, "uptime_s": 500.0},
        "engine": {"pool_tokens": 400000, "max_context": 400000, "slots": slots,
                   "conversations": [],
                   "archives": {"ram": 2, "ram_bytes": 2.0 * 2 ** 30, "disk": 0,
                                "disk_bytes": 0.0, "pinned_bytes": 0.0},
                   "events": {"grow": 100, "move": 5, "evict": evict, "pause": pause,
                              "resume": 0},
                   "slots_dynamic": {"queued": queued, "max": 4, "peak": 2, "dynamic": True,
                                     "reclaims": 0, "active": 2}},
        "history": hist,
        "gpus": [{"i": 0, "mem": 24000000000, "mem_total": 25769803776, "util": 50,
                  "power": 100.0, "temp": 50, "clock": 1500},
                 {"i": 1, "mem": 23000000000, "mem_total": 25769803776, "util": 10,
                  "power": 120.0, "temp": 55, "clock": 1500}],
        "host_memory": {"mem_total_gb": 67.0, "mem_available_gb": 40.0,
                        "free_above_margin_gb": 30.0, "experts_gb": experts,
                        "experts_gb_estimate": 0.0, "archive_gb": 12.0, "prefix_gb": 0.5,
                        "ngram_gb": 20.8, "reduced": False, "why": [], "warnings": [],
                        "pressure": {"on": True, "stage": stage,
                                     "stage_name": "shrink the archive", "exhausted": False,
                                     "some_avg10": psi, "full_avg10": 1.0, "swapin_mbs": 0.0}},
        "host": {"prep": {"big": 10, "queued_small": 0, "inflight": 0, "max_inflight": 3,
                          "wait_ms": 100.0}},
        "sched": {"pauses": 0, "backfills": 0, "multi_batches": 10},
        "records": {"peak_tok_s": 900.0, "max_agents": 8, "longest_context": 800000},
    }


def self_test():
    checks = []

    def check(name, cond, detail=""):
        checks.append((name, bool(cond), detail))

    broker = {"requests_active": 3.0, "agents_running": 5.0, "leases_active": 5.0,
              "reserved_tokens": 1000.0}
    hist_a = [{"t": 995.0, "dec": 10, "pre": 100.0, "active": 2, "queued": 0, "power": 220.0},
              {"t": 996.0, "dec": 20, "pre": 100.0, "active": 2, "queued": 0, "power": 220.0}]
    a = make_sample(_syn(5000, 2000, 10, 0, hist_a), broker, None, arm="syn", now=1000.0,
                    keep_s=6.0)
    hist_b = [{"t": float(1001 + i), "dec": 30, "pre": 50.0, "active": 2, "queued": 0,
               "power": 250.0} for i in range(10)]
    b = make_sample(_syn(5600, 2240, 16, 2, hist_b, fill=(99000, 50000)), broker, a,
                    arm="syn", now=1010.0, keep_s=6.0)
    check("fill 90 pct", abs(a["engine"]["slots"][0]["fill"] - 90.0) < 1e-9,
          "%.1f" % a["engine"]["slots"][0]["fill"])
    check("al_cum 2.5", abs((a["al_cum"] or 0.0) - 2.5) < 1e-9, str(a["al_cum"]))
    check("al first sample equals cum", abs((a["al"] or 0.0) - 2.5) < 1e-9, str(a["al"]))
    check("tps_1s from history", a["tps_1s"] == [10.0, 20.0], str(a["tps_1s"]))
    check("flag fill_hi at 90 pct", any(f.startswith("fill_hi=") for f in a["flags"]),
          str(a["flags"]))
    check("flag experts_host", any(f.startswith("experts_host=") for f in a["flags"]),
          str(a["flags"]))
    check("flag pressure stage 3", any(f.startswith("pressure=") for f in a["flags"]),
          str(a["flags"]))
    check("delta gen 600", (b["delta"] or {}).get("gen_tokens") == 600,
          str((b["delta"] or {}).get("gen_tokens")))
    check("delta al 2.5", abs(((b["delta"] or {}).get("al") or 0.0) - 2.5) < 1e-9,
          str((b["delta"] or {}).get("al")))
    check("tps_win 60", abs((b["tps_win"] or 0.0) - 60.0) < 1e-9, str(b["tps_win"]))
    check("evict 36 per min", abs(((b["delta"] or {}).get("evict_pm") or 0.0) - 36.0) < 1e-9,
          str((b["delta"] or {}).get("evict_pm")))
    check("pause 2", (b["delta"] or {}).get("pause") == 2, str((b["delta"] or {}).get("pause")))
    check("flag preempt", any(f.startswith("preempt=") for f in b["flags"]), str(b["flags"]))
    check("flag evict rate", any(f.startswith("evict=") for f in b["flags"]), str(b["flags"]))
    check("tps buckets 10", len(b["tps_1s"]) == 10, str(len(b["tps_1s"])))
    check("sum cap 200k", b["engine"]["sum_cap"] == 200000, str(b["engine"]["sum_cap"]))
    check("ctx used 149k", b["engine"]["ctx_used"] == 149000, str(b["engine"]["ctx_used"]))
    check("power 220 W", abs((b["power"] or 0.0) - 220.0) < 1e-9, str(b["power"]))
    check("util mean 30 pct", abs((b["util"] or 0.0) - 30.0) < 1e-9, str(b["util"]))
    check("stale sample", make_sample(None, None, None, arm="syn", now=1020.0)["stale"] is True)
    check("gnum 860160", gnum(860160) == "860k", gnum(860160))
    check("fnum none", fnum(None) == "-", fnum(None))
    check("pct linear", abs((pct([1, 2, 3, 4], 0.5) or 0.0) - 2.5) < 1e-9,
          str(pct([1, 2, 3, 4], 0.5)))
    check("ci95 mean 2", abs((ci95([1, 2, 3])[0] or 0.0) - 2.0) < 1e-9, str(ci95([1, 2, 3])))
    check("ci95 sd 1", abs((ci95([1, 2, 3])[1] or 0.0) - 1.0) < 1e-9,
          str(ci95([1, 2, 3])[1]))
    check("ci95 half", abs((ci95([1, 2, 3])[2] or 0.0) - 2.4841) < 0.001,
          str(ci95([1, 2, 3])[2]))
    summary = summarize([a, b])
    check("window 10 s", abs(summary["window"]["duration_s"] - 10.0) < 1e-9,
          str(summary["window"]["duration_s"]))
    check("tps mean 27.5", abs((summary["tps"]["mean"] or 0.0) - 27.5) < 1e-9,
          str(summary["tps"]["mean"]))
    check("evict total 6", summary["churn"]["evict"] == 6, str(summary["churn"]["evict"]))
    check("evict 36 per min", abs((summary["churn"]["evict_pm"] or 0.0) - 36.0) < 1e-9,
          str(summary["churn"]["evict_pm"]))
    check("slot0 fill_max 99", abs((summary["slots"][0]["fill_max"] or 0.0) - 99.0) < 1e-9,
          str(summary["slots"][0]["fill_max"]))
    check("verdict bad fill", any("slot_fill" in m for m in summary["verdict"]["bad"]),
          str(summary["verdict"]["bad"]))
    check("verdict bad experts", any("experts_host" in m for m in summary["verdict"]["bad"]),
          str(summary["verdict"]["bad"]))
    check("verdict bad evictions", any("evictions" in m for m in summary["verdict"]["bad"]),
          str(summary["verdict"]["bad"]))
    check("verdict bad preempt", any("preemptions" in m for m in summary["verdict"]["bad"]),
          str(summary["verdict"]["bad"]))
    with_tasks = summarize([a, b], tasks=12)
    check("tasks 4320 per h", abs((with_tasks["tasks"]["per_h"] or 0.0) - 4320.0) < 1e-9,
          str(with_tasks["tasks"]["per_h"]))
    clean_broker = {"requests_active": 2.0, "agents_running": 5.0, "leases_active": 5.0,
                    "reserved_tokens": 1000.0}
    clean_hist = [{"t": 999.0, "dec": 40, "pre": 500.0, "active": 2, "queued": 0,
                   "power": 240.0}]
    clean = make_sample(_syn(5000, 2000, 0, 0, clean_hist, fill=(50000, 40000), experts=0.0,
                             stage=1, psi=0.4), clean_broker, None, arm="syn", now=1000.0, keep_s=6.0)
    clean_summary = summarize([clean])
    check("clean verdict ok", clean_summary["verdict"]["ok"] is True,
          str(clean_summary["verdict"]))
    check("clean flags empty", clean["flags"] == [], str(clean["flags"]))
    log_path = os.path.join(tempfile.mkdtemp(prefix="winm_log_"), "qe.log")
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("[chat] slot 0 prompt 42759 (cached 41834, prefill 1727 tok/s) | gen 972"
                 " @ 51.9 tok/s | stop\n")
        fh.write("[hoststats] 60s: steps=3978 lookup_steps=149 (4%) offered=1153"
                 " accepted=611 (53%) rows/step=3.22 | groups=[2, 2, 0] moves=+0"
                 " calls=+1226 | prep big=+20 queued=0 max_inflight=3 wait_ms=6369"
                 " run_ms=78624 | env_pin tried=+20 pinned=+20\n")
        fh.write("[chat] slot 2 prompt 90077 (cached 79907, prefill 1370 tok/s) | gen 216"
                 " @ 21.6 tok/s | stop\n")
    view = LogTail(log_path).view() or {}
    check("log rows/step", abs((view.get("rows_per_step") or 0.0) - 3.22) < 1e-9,
          str(view.get("rows_per_step")))
    check("log accepted 53 pct", abs((view.get("accepted_pct") or 0.0) - 53.0) < 1e-9,
          str(view.get("accepted_pct")))
    check("log lookup 4 pct", abs((view.get("lookup_pct") or 0.0) - 4.0) < 1e-9,
          str(view.get("lookup_pct")))
    check("log prep wait", abs((view.get("prep_wait_ms") or 0.0) - 6369.0) < 1e-9,
          str(view.get("prep_wait_ms")))
    check("log req n 2", view.get("req_n") == 2, str(view.get("req_n")))
    check("log cached 91.6 pct", abs((view.get("req_cached_pct") or 0.0) - 91.6) < 0.1,
          str(view.get("req_cached_pct")))
    check("log tps p95 50.4", abs((view.get("req_tps_p95") or 0.0) - 50.4) < 1e-9,
          str(view.get("req_tps_p95")))
    tmp = tempfile.mkdtemp(prefix="winm_rep_")
    paths = []
    for tag, arm, gen, fill in (("pp1", "w64-pp", 5600, (99000, 50000)),
                                 ("pp2", "w64-pp", 5400, (96000, 48000)),
                                 ("base1", "w64-base", 4000, (70000, 45000))):
        path = os.path.join(tmp, tag + ".jsonl")
        rows = [{"kind": "meta", "schema": SCHEMA, "arm": arm, "build": "test", "path": path,
                 "url": "synthetic", "started_iso": iso(1000.0)}, a]
        rows.append(make_sample(_syn(gen, 2240, 16, 0, hist_b, fill=fill), broker, a,
                                arm=arm, now=1010.0, keep_s=6.0))
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        paths.append(path)
    groups = group_files(paths, ["w64-pp", "w64-pp", "w64-base"])
    check("groups 2 arms", len(groups) == 2, str([g[0] for g in groups]))
    arms = [arm_agg(name, [file_agg(meta, samples) for meta, samples in runs])
            for name, runs in groups]
    check("arm pp 2 runs", arms[0]["runs"] == 2, str(arms[0]["runs"]))
    check("arm pp has sd", arms[0]["tps_mean"]["sd"] is not None, str(arms[0]["tps_mean"]))
    text = render_report(arms)
    check("report table head", "| arm | runs |" in text, "")
    check("report mean plus sd", "+/-" in text, "")
    check("report arm names", "w64-pp" in text and "w64-base" in text, "")
    check("report slot table", "| s0 |" in text, "")
    check("report shows bad", "BAD" in text, "")
    lazy = make_sample(_syn(5600, 2150, 10, 0, hist_b, fill=(95000, 50000)), broker, a,
                       arm="syn", now=1010.0, keep_s=6.0)
    check("al is rate tokens_per_step", abs((lazy["al"] or 0.0) - 2.5) < 1e-9, str(lazy["al"]))
    check("al_win is the window ratio", abs((lazy["al_win"] or 0.0) - 4.0) < 1e-9,
          str(lazy["al_win"]))
    lazy_summary = summarize([a, lazy])
    check("dynamic fill is a warn, not bad",
          not any("slot_fill" in m for m in lazy_summary["verdict"]["bad"]),
          str(lazy_summary["verdict"]["bad"]))
    check("dynamic fill warns", any("slot_fill" in m for m in lazy_summary["verdict"]["warn"]),
          str(lazy_summary["verdict"]["warn"]))
    def no_dyn(stats):
        stats["engine"]["slots_dynamic"] = dict(stats["engine"]["slots_dynamic"])
        stats["engine"]["slots_dynamic"]["dynamic"] = False
        return stats
    static_first = make_sample(no_dyn(_syn(5000, 2000, 10, 0, hist_a)), broker, None,
                               now=1000.0, keep_s=6.0)
    static_second = make_sample(no_dyn(_syn(5600, 2150, 10, 0, hist_b, fill=(94000, 50000))),
                                broker, static_first, now=1010.0, keep_s=6.0)
    static_summary = summarize([static_first, static_second])
    check("static fill is bad", any("slot_fill" in m for m in static_summary["verdict"]["bad"]),
          str(static_summary["verdict"]["bad"]))
    queued = make_sample(_syn(5600, 2150, 10, 0, hist_b, queued=2), broker, a, now=1010.0,
                         keep_s=6.0)
    queued_summary = summarize([a, queued])
    check("queue 2 is bad", any("queue" in m for m in queued_summary["verdict"]["bad"]),
          str(queued_summary["verdict"]["bad"]))
    ok = all(c[1] for c in checks)
    for name, cond, detail in checks:
        print("%s  %-32s %s" % ("PASS" if cond else "FAIL", name, "" if cond else detail))
    print("%d checks, %d failed" % (len(checks), len([c for c in checks if not c[1]])))
    return ok

def run_collector(args):
    interval = args.interval if args.interval is not None else (
        args.watch_interval if args.watch else DEFAULT_INTERVAL)
    interval = max(0.2, float(interval))
    out = None
    if args.out:
        directory = os.path.dirname(os.path.abspath(args.out))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
        out = open(args.out, "w" if args.overwrite else "a", encoding="utf-8")
    tail = LogTail(args.log, args.log_tail_kb) if args.log else None
    arm = args.arm[0] if args.arm else None
    t0 = time.monotonic()
    deadline = (t0 + float(args.duration)) if (args.duration is not None and not args.forever) else None
    prev = None
    samples = []
    n_live = 0
    n_stale = 0
    wrote_meta = bool(args.out and os.path.exists(args.out) and os.path.getsize(args.out) > 0
                      and not args.overwrite)
    next_at = t0
    try:
        while True:
            now = time.time()
            stats, serr = get_stats(args.url)
            broker = None if args.no_broker else get_broker(args.broker)
            sample = make_sample(stats, broker, prev, arm=arm, tail=tail.view() if tail else None,
                                 now=now, keep_s=min(300.0, interval + 1.0),
                                 errors=[serr] if serr else None)
            sample["win_s"] = round(time.monotonic() - t0, 1)
            if stats is not None:
                prev = sample
                n_live += 1
            else:
                n_stale += 1
            samples.append(sample)
            if out is not None:
                if not wrote_meta:
                    core = stats or {}
                    meta = {"kind": "meta", "schema": SCHEMA, "tool": "win_metrics.py",
                            "path": os.path.abspath(args.out), "started_ts": round(now, 3),
                            "started_iso": iso(now), "url": args.url,
                            "broker": None if args.no_broker else args.broker,
                            "interval": interval, "arm": arm, "log": args.log,
                            "build": core.get("build"), "version": core.get("version"),
                            "model": core.get("name"), "records": core.get("records")}
                    out.write(json.dumps(meta) + "\n")
                    wrote_meta = True
                out.write(json.dumps(sample) + "\n")
                out.flush()
            if args.watch:
                print(watch_line(sample), flush=True)
            if serr and (n_stale <= 2 or n_stale % 20 == 0):
                print("[win_metrics] stats fetch failed: %s" % serr, file=sys.stderr)
            next_at += interval
            now_mono = time.monotonic()
            if deadline is not None and now_mono >= deadline:
                break
            wait = next_at - now_mono
            if deadline is not None:
                wait = min(wait, deadline - now_mono)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print("", file=sys.stderr)
        print("[win_metrics] interrupted", file=sys.stderr)
    finally:
        if out is not None:
            out.close()
    if args.summary and samples:
        summary = summarize(samples, tasks=args.tasks)
        if args.json:
            print(json.dumps(summary, indent=1, default=str))
        else:
            print("")
            print_summary(summary)
    if not args.quiet:
        print("[win_metrics] %d samples (%d live, %d stale)%s" % (
              len(samples), n_live, n_stale, (" -> " + args.out) if args.out else ""),
              file=sys.stderr)
    return 0 if n_live else 3


EPILOG = "\n".join([
    "examples:",
    "  win_metrics.py --out /tmp/w64_pp.jsonl --interval 5 --duration 900 --summary",
    "  win_metrics.py --watch --out /tmp/w64_pp.jsonl --interval 5 --forever",
    "  win_metrics.py --watch --log docker:gpu-broker-qengine",
    "  win_metrics.py --from /tmp/w64_pp.jsonl --summary --tasks 120",
    "  win_metrics.py --from a.jsonl b.jsonl --arm w64-pp --arm w64-base --report --tasks 120",
    "  win_metrics.py --self-test",
])


def build_parser():
    parser = argparse.ArgumentParser(
        prog="win_metrics.py",
        description="Window analytics for an 8-agent QEngine run: per-slot context, speed,"
                    " acceptance, queueing, evictions and host health.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG)
    parser.add_argument("--url", default=DEFAULT_URL, help="stats JSON (default %(default)s)")
    parser.add_argument("--broker", default=DEFAULT_BROKER,
                        help="broker metrics JSON (default %(default)s)")
    parser.add_argument("--no-broker", action="store_true", help="do not sample the broker")
    parser.add_argument("--out", metavar="JSONL", help="append one JSON line per sample here")
    parser.add_argument("--overwrite", action="store_true", help="truncate --out instead of appending")
    parser.add_argument("--interval", type=float,
                        help="seconds between samples (default 5, or --watch-interval with --watch)")
    parser.add_argument("--duration", type=float, metavar="S", help="stop after S seconds")
    parser.add_argument("--forever", action="store_true", help="run until Ctrl-C")
    parser.add_argument("--watch", action="store_true", help="print one compact line per sample")
    parser.add_argument("--watch-interval", type=float, default=DEFAULT_WATCH_INTERVAL, metavar="S",
                        help="seconds between watch lines (default %(default)s)")
    parser.add_argument("--summary", action="store_true", help="print the window summary")
    parser.add_argument("--from", dest="src", nargs="+", metavar="JSONL",
                        help="JSONL file(s) to read with --summary or --report")
    parser.add_argument("--report", action="store_true", help="print the markdown report")
    parser.add_argument("--title", help="report title")
    parser.add_argument("--tasks", type=int, metavar="N",
                        help="tasks completed in the window (for tasks/h)")
    parser.add_argument("--arm", action="append", metavar="NAME",
                        help="arm name; repeat one per file to compare arms")
    parser.add_argument("--log", metavar="PATH|docker:NAME",
                        help="server log for rows/step, accept rate and per-request tok/s")
    parser.add_argument("--log-tail-kb", type=int, default=512, metavar="KB",
                        help="log tail window (default %(default)s)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument("--quiet", action="store_true", help="no footer on stderr")
    parser.add_argument("--self-test", action="store_true",
                        help="run the synthetic self-test and exit (no network)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if self_test() else 1
    src = expand_paths(args.src or [])
    if args.tasks is not None and args.tasks < 0:
        print("--tasks must be >= 0", file=sys.stderr)
        return 2
    if args.arm and src and len(args.arm) not in (1, len(src)):
        print("--arm: one name for all files or one per file (%d names, %d files)" %
              (len(args.arm), len(src)), file=sys.stderr)
        return 2
    if args.report:
        if not src:
            parser.print_usage(sys.stderr)
            print("--report needs --from JSONL", file=sys.stderr)
            return 2
        return run_report(args, src)
    if args.summary and src:
        return run_files_summary(args, src)
    if not (args.out or args.watch or args.duration is not None or args.forever):
        parser.print_usage(sys.stderr)
        print("nothing to do: give --out / --watch / --duration S / --forever,", file=sys.stderr)
        print("or --from JSONL with --summary or --report", file=sys.stderr)
        return 2
    return run_collector(args)


if __name__ == "__main__":
    sys.exit(main())
