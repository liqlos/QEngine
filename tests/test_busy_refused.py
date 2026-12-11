"""CPU test: a start refused because every slot holds a protected conversation (FLASH_EVICT_MIN_IDLE_S, engine code
QE_START_PROTECTED) answers HTTP 503 with code engine_busy_protected and Retry-After, never 500, on both APIs, streamed
or not; the next request is served. A streamed reply that is not refused is unchanged. No GPU.

  QE_MOCK_MODEL=/path/model python tests/test_busy_refused.py
"""
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv
MODEL = os.environ.get("QE_MOCK_MODEL", os.path.join(HERE, "..", "models", "Qwen3.8-Flash-Next-QE-INT4"))
TMP = tempfile.mkdtemp(prefix="qe_busy_")
os.environ.update(QE_DIAG_LOG=os.path.join(TMP, "diag.log"), QE_WARMUP="0")
import app  # noqa: E402
import engine  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

so = os.path.join(TMP, "mock.so")
subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "mock_engine.c")])
script = os.path.join(TMP, "script.txt")
args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0", "--stats-file", os.path.join(TMP, "stats.json")])
tok, _, _ = args.profile.tokenizer()
with open(script, "w") as f:
    f.write(",".join(map(str, tok.encode("Fine.<|im_end|>", add_special_tokens=False).ids)) + "\n")
os.environ.update(QE_MOCK_SCRIPT=script, QE_MOCK_LOG=os.path.join(TMP, "log.txt"))
gen = app.Generator(args)
c = TestClient(app.build_app(gen, args))
name = c.get("/v1/models").json()["data"][0]["id"]
oai = {"model": name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}
ant = {"model": name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}
P = engine.StartRefused.PROTECTED

assert P == -6 and engine.StartRefused(P).busy and not engine.StartRefused(P).retry
assert not engine.StartRefused(engine.StartRefused.NO_ROOM).busy
assert not app.bad_input(engine.StartRefused(P)) and app.engine_busy(engine.StartRefused(P))
assert app.bad_input(engine.StartRefused(engine.StartRefused.TOO_LONG))


def refuse_once():
    engine._TEST_REFUSE[:] = [P]


refuse_once()
r = c.post("/v1/chat/completions", json=oai)
assert r.status_code == 503, (r.status_code, r.text[:300])
assert r.headers["retry-after"] == str(app.BUSY_RETRY_S), r.headers
e = r.json()["error"]
assert e["code"] == "engine_busy_protected" and "engine_busy_protected" in e["message"], e

refuse_once()
r = c.post("/v1/chat/completions", json=dict(oai, stream=True))
assert r.status_code == 503 and r.headers["retry-after"], (r.status_code, r.text[:300])
assert r.json()["error"]["code"] == "engine_busy_protected", r.text[:300]

refuse_once()
r = c.post("/v1/messages", json=ant)
assert r.status_code == 503 and r.headers["retry-after"], (r.status_code, r.text[:300])
assert r.json()["error"]["code"] == "engine_busy_protected" and r.json()["error"]["type"] == "overloaded_error", r.text[:300]

refuse_once()
r = c.post("/v1/messages", json=dict(ant, stream=True))
assert r.status_code == 503 and r.headers["retry-after"], (r.status_code, r.text[:300])
assert r.json()["error"]["code"] == "engine_busy_protected", r.text[:300]

engine._TEST_REFUSE[:] = [engine.StartRefused.TOO_LONG]
r = c.post("/v1/chat/completions", json=oai)
assert r.status_code == 400, (r.status_code, r.text[:200])

engine._TEST_REFUSE[:] = [engine.StartRefused.NO_ROOM]
r = c.post("/v1/chat/completions", json=oai)
assert r.status_code == 503 and r.json()["error"]["code"] == "engine_no_room" and r.headers["retry-after"], (r.status_code, r.text[:300])

calls = []
gen.engine.mark_finished = lambda slot, used: calls.append((slot, used)) or True
gen.engine.slot_used = lambda slot: 7
sess = []
gen.engine.set_session = lambda key, own_min=0: sess.append((key, own_min))
r = c.post("/v1/chat/completions", json=oai, headers={"x-qe-session": "agent-1"})
assert r.status_code == 200 and "Fine" in r.text, r.text[:300]
assert dict(gen.sessions.get("agent-1")) == {0: 7}, dict(gen.sessions)
assert sess and sess[-1][0] == "agent-1" and sess[-1][1] > 0, sess
assert engine.Engine.session_hash("agent-1") == engine.Engine.session_hash("agent-1") != engine.Engine.session_hash("agent-2")
assert engine.Engine.session_hash(None) == 0 and engine.Engine.session_hash("agent-1") != 0
r = c.post("/v1/qe/session/finish", json={"session": "nobody"})
assert r.status_code == 200 and r.json()["marked"] is False and not calls
r = c.post("/v1/qe/session/finish", json={})
assert r.status_code == 400
gen.sessions["agent-1"][3] = 11
r = c.post("/v1/qe/session/finish", json={"session": "agent-1"})
assert r.status_code == 200 and r.json()["marked"] is True
import time
for _ in range(100):
    if calls:
        break
    time.sleep(0.02)
assert sorted(calls) == [(0, 7), (3, 11)], calls
assert "agent-1" not in gen.sessions

r = c.post("/v1/chat/completions", json=oai)
assert r.status_code == 200 and "Fine" in r.text, r.text[:300]
r = c.post("/v1/chat/completions", json=dict(oai, stream=True))
assert r.status_code == 200 and "Fine" in r.text and "[DONE]" in r.text, r.text[:300]
r = c.post("/v1/messages", json=dict(ant, stream=True))
assert r.status_code == 200 and "message_stop" in r.text, r.text[:300]

app.BUSY_PEEK_S = 0
refuse_once()
r = c.post("/v1/chat/completions", json=dict(oai, stream=True))
assert r.status_code == 200 and "engine_busy_protected" in r.text and '"code": "engine_busy_protected"' in r.text, r.text[:300]
print("test_busy_refused: ok", flush=True)
os._exit(0)
