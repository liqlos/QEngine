#!/usr/bin/env python3
"""vram_reserve_probe.py - измеряет резерв VRAM под чужие приложения (Blender/Unity/десктоп).

Сам пробник НЕ трогает CUDA: hog - отдельный процесс (torch), всё остальное - HTTP к движку,
nvidia-smi и (опционально) docker logs. Определяет, при каком чужом потреблении движок начинает
выселять экспертов, и какой FLASH_EC_MARGIN_MB нужен, чтобы этого не было.

  # только проверить текущий запас (без hog):
  python3 bench/w64/vram_reserve_probe.py --stats http://127.0.0.1:18161/api/stats --target 3.0,2.5

  # полный прогон: 8 сессий, hog 1.8 / 2.5 / 3.4 ГБ на GPU0
  python3 bench/w64/vram_reserve_probe.py --stats http://127.0.0.1:18161/api/stats \
      --base http://127.0.0.1:18160 --load 8 --hog 1.8,2.5,3.4 --hog-card 0 --target 3.0,2.5

Вытеснение считается как в docs/MASTER.md §17: host_backed_mb + fx_given_back_mb из
/api/stats -> parallel.vram[] (+ кумулятивные moves_to_host / moves_back).
"""
import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

HOG_PY = r'''
import sys, time, torch
gb = float(sys.argv[1]); card = int(sys.argv[2]); hold = float(sys.argv[3])
torch.cuda.set_device(card)
n = int(gb * (1 << 30)); step = 256 << 20
bufs = []
while n > 0:
    k = min(step, n)
    bufs.append(torch.empty(k, dtype=torch.uint8, device="cuda:%d" % card).fill_(1))
    n -= k
free, total = torch.cuda.mem_get_info(card)
print("hog ready %.2f GB on cuda:%d (%.2f GB free)" % (gb, card, free / 2**30), flush=True)
time.sleep(hold)
'''

TAILS = [
    "Think through the design in detail: invariants, failure modes, how each is verified. Then state the next step.",
    "Enumerate the alternatives, weigh them, then decide the next step.",
    "Walk the code paths that matter here step by step and decide what to inspect next.",
    "Review everything above for mistakes, summarise what is known, then pick the next command.",
]


def run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except Exception as ex:  # nvidia-smi отсутствует, docker недоступен и т.п.
        return -1, "", repr(ex)


def nvidia_smi():
    """[{index, used_mb, free_mb, util, power_w, temp_c}] или [] если nvidia-smi нет."""
    if not shutil.which("nvidia-smi"):
        return []
    rc, out, _ = run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu",
                      "--format=csv,noheader,nounits"])
    if rc != 0:
        return []
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6:
            continue
        try:
            rows.append({"index": int(f[0]), "used_mb": float(f[1]), "free_mb": float(f[2]),
                         "util": float(f[3]), "power_w": float(f[4]), "temp_c": float(f[5])})
        except ValueError:
            continue
    return rows


def get_json(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return None


def vram_stats(url):
    """parallel.vram[] из /api/stats: [{card, free_mb, host_backed_mb, fx_given_back_mb, ...}]."""
    j = get_json(url)
    if not j:
        return None, None
    par = j.get("parallel") or {}
    return par, par.get("vram")


def hb_mb(row):
    return float(row.get("host_backed_mb") or 0) + float(row.get("fx_given_back_mb") or 0)


class Sampler(threading.Thread):
    """Фоновые сэмплы stats + nvidia-smi на время фазы."""

    def __init__(self, stats_url, period):
        super().__init__(daemon=True)
        self.url, self.period = stats_url, period
        self.stop_ev = threading.Event()
        self.samples = []  # (t, {card: free_mb}, {card: hb_mb}, {card: moves_to_host})
        self.smi = []

    def run(self):
        while not self.stop_ev.is_set():
            _, v = vram_stats(self.url)
            if v:
                self.samples.append((time.time(),
                                     {int(r["card"]): float(r["free_mb"]) for r in v},
                                     {int(r["card"]): hb_mb(r) for r in v},
                                     {int(r["card"]): float(r.get("moves_to_host") or 0) for r in v}))
            s = nvidia_smi()
            if s:
                self.smi.append(s)
            self.stop_ev.wait(self.period)

    def gpu(self, card):
        """util / power / used по сэмплам nvidia-smi за фазу."""
        u = [x["util"] for s in self.smi for x in s if x["index"] == card]
        p = [x["power_w"] for s in self.smi for x in s if x["index"] == card]
        m = [x["used_mb"] for s in self.smi for x in s if x["index"] == card]
        return {"util_mean": round(statistics.mean(u), 1) if u else None,
                "power_mean_w": round(statistics.mean(p), 1) if p else None,
                "used_max_mb": max(m) if m else None}


def start_hog(a, gb, card):
    """Отдельный процесс-аллокатор. Возвращает Popen или None, если torch недоступен."""
    if a.hog_cmd:
        return subprocess.Popen(a.hog_cmd.format(gb=gb, card=card), shell=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    py = a.hog_python or sys.executable
    rc, out, err = run([py, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"], timeout=120)
    if rc != 0:
        print("[probe] hog недоступен (%s: torch/cuda нет: %s): режим occupancy-check" % (py, (err or out).strip()[:120]))
        return None
    return subprocess.Popen([py, "-c", HOG_PY, str(gb), str(card), str(a.hold_s)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def stop_hog(p):
    if not p:
        return
    try:
        p.terminate()
        p.wait(timeout=30)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def wait_settle(a, card, seconds, quiet_s=0.0):
    """Ждёт, пока занятая память карты перестанет меняться (или seconds)."""
    t0 = time.time()
    prev, still = None, 0
    while time.time() - t0 < seconds:
        cur = next((x["used_mb"] for x in nvidia_smi() if x["index"] == card), None)
        still = still + 1 if cur is not None and prev is not None and abs(cur - prev) < 32 else 0
        prev = cur
        if quiet_s and still * a.sample_s >= quiet_s:
            return
        time.sleep(a.sample_s)


def one_request(base, session, prompt, max_tokens, res, i):
    body = {"model": "local", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-QE-Session": session})
    t0 = time.time()
    first = last = None
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices") or []:
                    dl = ch.get("delta") or {}
                    if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                        now = time.time()
                        first = first or now
                        last = now
    except Exception as ex:
        res[i] = {"error": repr(ex)[:160]}
        return
    comp = int(usage.get("completion_tokens") or 0)
    res[i] = {"t0": t0, "tps": comp / max(1e-6, (last - first)) if first and last and last > first else 0.0,
              "prompt": int(usage.get("prompt_tokens") or 0), "completion": comp}


def wave(a, n, round_no):
    res = [None] * n
    th = []
    for i in range(n):
        prompt = ("Notes from the previous step:\n" + ("the parser handles the empty line by emitting a debug row; " * 24)
                  + "\n\n" + TAILS[(round_no + i) % len(TAILS)] + " (round %d)" % round_no)
        th.append(threading.Thread(target=one_request, args=(a.base, "vr-%d-%d" % (round_no, i), prompt,
                                                             a.max_tokens, res, i)))
    t0 = time.time()
    [t.start() for t in th]
    [t.join() for t in th]
    ok = [r for r in res if r and "tps" in r]
    return {"ok": len(ok), "n": n, "wall_s": round(time.time() - t0, 1),
            "median_tps": round(statistics.median([r["tps"] for r in ok]), 1) if ok else 0.0,
            "errors": [r["error"] for r in res if r and "error" in r][:3]}


def phase(a, name, card, hog_gb, do_load, round_no):
    s = Sampler(a.stats, a.sample_s)
    s.start()
    time.sleep(min(3.0, a.settle_s))
    load = wave(a, a.load, round_no) if (do_load and a.load > 0) else None
    time.sleep(a.sample_s)
    s.stop_ev.set()
    s.join(timeout=30)
    free = [f.get(card) for _, f, _, _ in s.samples if f.get(card) is not None]
    hbv = [h.get(card) for _, _, h, _ in s.samples if h.get(card) is not None]
    mv = [m.get(card) for _, _, _, m in s.samples if m.get(card) is not None]
    fmin_by, hbmax_by = {}, {}
    for _, f, h, _ in s.samples:
        for c, val in f.items():
            fmin_by[c] = min(fmin_by.get(c, 1e18), val)
        for c, val in h.items():
            hbmax_by[c] = max(hbmax_by.get(c, 0.0), val)
    return {"phase": name, "hog_gb": hog_gb, "card": card,
            "free_min_by_card": fmin_by, "hb_max_by_card": hbmax_by,
            "free_min_mb": min(free) if free else None, "free_max_mb": max(free) if free else None,
            "hb_max_mb": max(hbv) if hbv else None, "hb_end_mb": hbv[-1] if hbv else None,
            "moves_to_host_delta": (mv[-1] - mv[0]) if mv else None,
            "gpu": s.gpu(card), "load": load}


def docker_log_scan(a):
    if not a.container:
        return []
    rc, out, err = run(["docker", "logs", "--tail", "4000", a.container], timeout=60)
    txt = out + err
    pat = re.compile(r"expert budget|VRAM pressure|VRAM free again|VRAM reserve|GiB free", re.I)
    return [l for l in txt.splitlines() if pat.search(l)][-12:]


def main():
    ap = argparse.ArgumentParser(description="Резерв VRAM под чужие приложения: замер и подбор FLASH_EC_MARGIN_MB")
    ap.add_argument("--stats", default="http://127.0.0.1:18161/api/stats", help="/api/stats движка (parallel.vram[])")
    ap.add_argument("--base", default="http://127.0.0.1:18160", help="OpenAI-совместимый вход движка (для нагрузки)")
    ap.add_argument("--cards", default="0,1", help="какие карты отчитывать")
    ap.add_argument("--target", default="3.0,2.5", help="цель: свободно ГБ на карту (пик чужого + 0.3)")
    ap.add_argument("--load", type=int, default=0, help="сессий в волне (0 = без нагрузки)")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--hog", default="", help="список ГБ через запятую: 1.8,2.5,3.4 (пусто = только проверка)")
    ap.add_argument("--hog-card", type=int, default=0)
    ap.add_argument("--hog-cmd", default="", help="своя команда hog: {gb} {card} (shell)")
    ap.add_argument("--hog-python", default="", help="python с torch (по умолчанию sys.executable)")
    ap.add_argument("--hold-s", type=float, default=1800.0, help="сколько hog держит память")
    ap.add_argument("--settle-s", type=float, default=25.0)
    ap.add_argument("--sample-s", type=float, default=2.0)
    ap.add_argument("--container", default="", help="имя контейнера: грепнуть лог движка")
    ap.add_argument("--wave-settle-s", type=float, default=8.0, help="после остановки hog ждать regrow")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    cards = [int(x) for x in a.cards.split(",") if x.strip() != ""]
    targets = [float(x) for x in a.target.split(",")]
    target = {c: targets[i if i < len(targets) else -1] for i, c in enumerate(cards)}
    if a.hog_card not in target:  # the hog card must have a target, otherwise its verdict is vacuous
        target[a.hog_card] = targets[0]
        print("[probe] WARNING: --cards does not list GPU%d (the hog card); judging it against the "
              "first target %.2f ГБ" % (a.hog_card, targets[0]))
    hogs = [float(x) for x in a.hog.split(",") if x.strip() != ""]

    par, v = vram_stats(a.stats)
    if v is None:
        print("[probe] /api/stats недоступен: %s" % a.stats)
        smi = nvidia_smi()
        if not smi:
            print("[probe] нет ни stats, ни nvidia-smi: нечего мерить")
            return 2
        print("[probe] только nvidia-smi: %s" % ", ".join("GPU%d free %.0f MB" % (x["index"], x["free_mb"]) for x in smi))
        return 1
    print("[probe] режим: %s" % (par.get("mode") or "?"))
    rest = {int(r["card"]): float(r["free_mb"]) for r in v}
    hb_rest = {int(r["card"]): hb_mb(r) for r in v}
    need = {}
    for c in cards:
        f = rest.get(c) or 0.0
        need[c] = max(0.0, target[c] * 1024 - f)
        print("[probe] GPU%d: свободно в покое %.0f MB (%.2f ГБ), host-backed %.0f MB -> цель %.2f ГБ: %s"
              % (c, f, f / 1024.0, hb_rest.get(c, 0.0), target[c],
                 "OK" if need[c] == 0 else "МАЛО, нужно FLASH_EC_MARGIN_MB +%.0f МБ" % need[c]))

    out = {"mode": par.get("mode"), "rest_free_mb": rest, "rest_host_backed_mb": hb_rest,
           "target_gb": target, "margin_add_mb": need, "phases": [], "hogs": hogs}
    rnd = 0
    if not hogs:
        p = phase(a, "base", cards[0], 0.0, a.load > 0, rnd)
        out["phases"].append(p)
        for c in cards:
            print("[probe] база: GPU%d free_min %.0f MB, host-backed max %.0f MB, ток/с %s"
                  % (c, p["free_min_by_card"].get(c, 0), p["hb_max_by_card"].get(c, 0),
                     ("%.1f" % (p["load"] or {}).get("median_tps", 0)) if p["load"] else "-"))
    for gb in hogs:
        rnd += 1
        hog = start_hog(a, gb, a.hog_card)
        if hog is None:
            left = (rest.get(a.hog_card) or 0.0) - gb * 1024.0
            print("[probe] occupancy-check: hog %.2f ГБ на GPU%d оставит %.0f MB (цель %.0f MB): %s"
                  % (gb, a.hog_card, left, target[a.hog_card] * 1024,
                     "OK" if left >= target[a.hog_card] * 1024 else "БУДЕТ ВЫТЕСНЕНИЕ"))
            out["phases"].append({"phase": "occupancy", "hog_gb": gb, "card": a.hog_card, "left_mb": left})
            continue
        wait_settle(a, a.hog_card, a.settle_s, quiet_s=a.sample_s * 3)
        free_now = next((x["free_mb"] for x in nvidia_smi() if x["index"] == a.hog_card), None)
        took_mb = (rest.get(a.hog_card) or 0.0) - (free_now or 0.0)
        if free_now is not None and 0.0 <= took_mb < 0.5 * gb * 1024.0:
            # torch ran out of memory (or never allocated): without this the phase would report
            # "evicted 0, PASS" for exactly the sizes that were never applied
            print("[probe] hog %.2f ГБ не встал на GPU%d (взял %.0f МБ из %.0f): фаза пропущена"
                  % (gb, a.hog_card, took_mb, gb * 1024.0))
            stop_hog(hog)
            out["phases"].append({"phase": "hog_failed", "hog_gb": gb, "card": a.hog_card,
                                  "took_mb": took_mb})
            continue
        p = phase(a, "hog", a.hog_card, gb, True, rnd)
        stop_hog(hog)
        time.sleep(a.wave_settle_s)
        hb_after = vram_stats(a.stats)[1]
        p["hb_after_release_mb"] = {int(r["card"]): hb_mb(r) for r in (hb_after or [])}
        out["phases"].append(p)
        ev = max(0.0, (p["hb_max_mb"] or 0.0) - hb_rest.get(a.hog_card, 0.0))
        ld = p["load"]
        print("[probe] hog %.2f ГБ: free_min %.0f MB, host-backed max %.0f MB (+%.0f), moves_to_host +%.0f, "
              "ток/с %s, util %s%%, power %s W"
              % (gb, p["free_min_mb"] or 0, p["hb_max_mb"] or 0, ev, p["moves_to_host_delta"] or 0,
                 ("%.1f (ok %d/%d)" % (ld.get("median_tps", 0), ld.get("ok", 0), ld.get("n", 0))) if ld else "-",
                 p["gpu"].get("util_mean"), p["gpu"].get("power_mean_w")))

    logs = docker_log_scan(a)
    if logs:
        print("[probe] лог движка:")
        for l in logs:
            print("   " + l)
        out["log_lines"] = logs

    print("[probe] итог:")
    verdict = []
    for p in out["phases"]:
        if "free_min_mb" not in p:
            continue
        c = p["card"]
        ev = max(0.0, (p["hb_max_mb"] or 0.0) - hb_rest.get(c, 0.0))  # сколько экспертов ушло в host
        target_mb = target.get(c, 0.0) * 1024.0  # SETUP-VRAM-RESERVE 6.3: вытеснено 0 И free_min >= цель
        free_min = p["free_min_mb"] or 0.0
        why = []
        if ev > 32.0:
            why.append("вытеснено %.0f MB" % ev)
        if (p["moves_to_host_delta"] or 0) != 0:
            why.append("moves_to_host +%.0f" % (p["moves_to_host_delta"] or 0))
        if free_min < target_mb:
            why.append("free_min %.0f < цели %.0f MB" % (free_min, target_mb))
        ok = not why
        verdict.append((p["phase"], p["hog_gb"], ok, free_min, ev))
        print("[probe]   %-6s чужое %4.1f ГБ: %s (free_min %.0f MB, цель %.0f MB, вытеснено %.0f MB)%s"
              % (p["phase"], p["hog_gb"], "PASS" if ok else "FAIL", free_min, target_mb, ev,
                 "" if ok else " <- " + "; ".join(why)))
    bad = [x for x in verdict if not x[2]]
    if bad:
        worst = max(x[1] for x in bad)
        print("[probe]   FAIL при чужом %.1f ГБ: поднять FLASH_EC_MARGIN_MB на %.0f МБ на карту "
              "(цель - свободно_в_покое) и перезапустить движок" % (worst, max(need.values() or [0])))
    elif verdict:
        print("[probe]   PASS: резерв держит все проверенные размеры чужого")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print("[probe] json: %s" % a.json_out)
    return 1 if bad else 0  # the PASS/FAIL of SETUP-VRAM-RESERVE 6.3 is machine-checkable


if __name__ == "__main__":
    sys.exit(main())
