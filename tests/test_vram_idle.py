import os
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv
MODEL = os.environ.get("QE_MOCK_MODEL", os.path.join(HERE, "..", "models", "Qwen3.8-Flash-Next-QE-INT4"))
TMP = tempfile.mkdtemp(prefix="qe_vidle_")
os.environ.update(QE_DIAG_LOG=os.path.join(TMP, "diag.log"), QE_WARMUP="0")
import app  # noqa: E402
import engine  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

so = os.path.join(TMP, "mock.so")
subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "mock_engine.c")])
script = os.path.join(TMP, "script.txt")
log = os.path.join(TMP, "log.txt")
args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0", "--stats-file", os.path.join(TMP, "stats.json")])
tok, _, _ = args.profile.tokenizer()
with open(script, "w") as f:
    f.write(",".join(map(str, tok.encode("Fine.<|im_end|>", add_special_tokens=False).ids)) + "\n")
os.environ.update(QE_MOCK_SCRIPT=script, QE_MOCK_LOG=log)


def vlines(path=log):
    if not os.path.exists(path):
        return []
    return [ln.split() for ln in open(path) if ln.startswith("V ")]


os.environ.pop("QE_MOCK_VRAM_IDLE_MS", None)
gen0 = app.Generator(args)
assert gen0.engine.vram_idle_ms() == 0
time.sleep(1.2)
assert not vlines(), vlines()

os.environ["QE_MOCK_VRAM_IDLE_MS"] = "100"
gen = app.Generator(args)
assert gen.engine.vram_idle_ms() == 100
c = TestClient(app.build_app(gen, args))
time.sleep(1.5)
n0 = len(vlines())
assert n0 >= 5, n0
assert all(v[1] == "0" for v in vlines())

name = c.get("/v1/models").json()["data"][0]["id"]
for _ in range(3):
    r = c.post("/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})
    assert r.status_code == 200, r.text[:300]
time.sleep(0.6)
v = vlines()
assert len(v) > n0, (len(v), n0)
assert all(x[1] == "0" for x in v), v

log2 = os.path.join(TMP, "log2.txt")
os.environ["QE_MOCK_LOG"] = log2
args2 = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0", "--stats-file", os.path.join(TMP, "stats2.json"),
                        "--disk-cache", os.path.join(TMP, "dc"), "--persist-idle", "30", "--bg-archive", "0"])
gen2 = app.Generator(args2)
c2 = TestClient(app.build_app(gen2, args2))
time.sleep(0.6)
assert len(vlines(log2)) >= 2, vlines(log2)
r = c2.post("/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})
assert r.status_code == 200, r.text[:300]
time.sleep(0.3)
assert gen2.dirty
n2 = len(vlines(log2))
time.sleep(1.5)
assert gen2.dirty
assert len(vlines(log2)) == n2, (len(vlines(log2)), n2)
print("test_vram_idle: ok (%d idle calls, none while a reply ran, none while a disk persist was pending)" % len(v))
os._exit(0)
