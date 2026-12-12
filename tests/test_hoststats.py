import io
import os
import sys
import threading
import types
import contextlib

os.environ["QE_HOSTSTATS_S"] = "5"
nv = types.ModuleType("pynvml")
nv.nvmlInit = lambda: 1 / 0
sys.modules["pynvml"] = nv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import app

par = {"lookup_steps": 1000, "lookup_picked": 300, "lookup_offered": 2400, "lookup_accepted": 1200, "lookup_rows": 6000,
       "decode_group_sizes": [2, 2, 1], "decode_moves": 3, "decode_calls": 50,
       "pin": {"starts": 10, "pin_full": 6, "conv_full": 1, "partial": 2, "miss": 1, "tokens_saved": 60000, "tokens_missed": 12000}}
g = types.SimpleNamespace(engine=types.SimpleNamespace(par_info=lambda: par), finish_wait=[(1, 2)])
g.host_stats = lambda: app.Generator.host_stats(g)
h = g.host_stats()
assert h["engine_pin"]["starts"] == 10 and h["lookup"]["lookup_accepted"] == 1200 and h["groups"]["decode_group_sizes"] == [2, 2, 1], h
assert h["finish_wait"]["pending"] == 1 and "effort_tail" in h and "prep" in h and "outbox" in h
import json
json.dumps(h)

calls = {"n": 0}


def fake_sleep(s):
    calls["n"] += 1
    if calls["n"] > 2:
        raise SystemExit


class T:
    def __init__(self, target, daemon=None, name=None):
        self.target = target

    def start(self):
        try:
            self.target()
        except SystemExit:
            pass


app.time.sleep = fake_sleep
app.threading = types.SimpleNamespace(Thread=T, Lock=threading.Lock, Condition=threading.Condition)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    app.Generator.host_stats_log(g)
out = buf.getvalue()
assert out.count("[hoststats]") == 1, out
assert "steps=1000 lookup_steps=300 (30%)" in out and "accepted=1200 (50%)" in out and "groups=[2, 2, 1]" in out, out
assert "system-prefix starts=+10 pin=6 conv=1 partial=2 miss=1 saved=60000 missed=12000 tokens" in out, out
print("test_hoststats: ok")
