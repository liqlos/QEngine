import ast
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "..", "server", "app.py")).read()
fn = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "repetition_period")
ns = {}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "rp", "exec"), ns)
new = ns["repetition_period"]


def old(ids, max_period=200, min_span=600, min_reps=5):
    n = len(ids)
    for p in range(1, max_period + 1):
        span = max(min_span, min_reps * p)
        if span + p > n:
            break
        if ids[n - span:] == ids[n - span - p:n - p]:
            return p
    return 0


fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


rng = random.Random(7)
cases = 0
for _ in range(400):
    n = rng.randint(0, 3000)
    base = [rng.randint(0, 50) for _ in range(n)]
    check(new(base) == old(base), "random")
    p = rng.randint(1, 210)
    tail = [rng.randint(0, 9) for _ in range(p)]
    L = rng.randint(600, 2500)
    ids = base[:rng.randint(0, 800)] + (tail * (L // p + 2))[:L]
    for ms in (600, 100, 1200):
        check(new(ids, min_span=ms) == old(ids, min_span=ms), "periodic p=%d span=%d" % (p, ms))
        cases += 1
    ids2 = ids[:-1] + [ids[-1] + 1]
    check(new(ids2) == old(ids2), "periodic broken at the last token")
    ids3 = ids[:]
    ids3[len(ids3) - 600] += 1
    check(new(ids3) == old(ids3), "periodic broken at the span start")
big = [rng.randint(0, 99999) for _ in range(3000)]
t0 = time.perf_counter()
for _ in range(200):
    old(big)
t_old = time.perf_counter() - t0
t0 = time.perf_counter()
for _ in range(200):
    new(big)
t_new = time.perf_counter() - t0
print("repetition_period on 3000 tokens: old %.1f us, new %.1f us" % (t_old / 200 * 1e6, t_new / 200 * 1e6))
check(t_new < t_old, "faster")

code = "import sys, types; nv = types.ModuleType('pynvml'); nv.nvmlInit = lambda: 1/0; sys.modules['pynvml'] = nv; sys.path.insert(0, %r); import app; print(sys.getswitchinterval())" % os.path.join(HERE, "..", "server")
for env, want in (({}, 0.001), ({"QE_SWITCH_INTERVAL_S": "0.002"}, 0.002), ({"QE_SWITCH_INTERVAL_S": "0"}, 0.005)):
    e = dict(os.environ)
    e.pop("QE_SWITCH_INTERVAL_S", None)
    e.update(env)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e)
    if r.returncode != 0 and "No module named" in r.stderr:
        print("skip switch interval check:", r.stderr.strip().splitlines()[-1])
        break
    check(r.returncode == 0 and abs(float(r.stdout.strip().splitlines()[-1]) - want) < 1e-9, "switch interval %s -> %s (%s)" % (env, want, r.stdout.strip()[-20:] + r.stderr.strip()[-200:]))
if fails:
    sys.exit(1)
print("test_host_step: ok (%d periodic cases)" % cases)
