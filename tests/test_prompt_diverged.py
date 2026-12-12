import array
import collections
import os
import sys
import tempfile
import threading
import types

DIAG = os.path.join(tempfile.mkdtemp(), "diag.log")
os.environ["QE_DIAG_LOG"] = DIAG
for _n in ("uvicorn", "fastapi", "fastapi.responses"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
sys.modules["fastapi"].FastAPI = object
sys.modules["fastapi"].Request = object
sys.modules["fastapi.responses"].JSONResponse = object
sys.modules["fastapi.responses"].StreamingResponse = object
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import app

G = app.Generator
n = 0


def check(c, what):
    global n
    assert c, what
    n += 1


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


def gen():
    return types.SimpleNamespace(tok=Tok(), seg_lock=threading.Lock(), turns=collections.OrderedDict())


def job(ids, conv_id, turns, reused=100):
    conv = types.SimpleNamespace(id=conv_id, turns=turns)
    agent = types.SimpleNamespace(conv=conv)
    holder = types.SimpleNamespace(agent=agent)
    return types.SimpleNamespace(ids=holder, slot=2, reused=reused, affinity="a")


def run(g, j, ids):
    open(DIAG, "a").close()
    before = open(DIAG).read()
    cand = list(g.turns.get("a", []))
    G.check_prompt_diverged(g, j, array.array("i", ids), cand)
    return open(DIAG).read()[len(before):]


prev = list(range(1000, 1400))
g = gen()
G.remember(g, "a", prev, [7, 8, 9], 5)

ext = prev + [7, 8, 9] + [1, 2, 3]
check(run(g, job(ext, 5, 2), ext) == "", "an extending prompt logs nothing")

cut = prev[:300] + [55] + prev[301:] + [7, 8, 9, 4]
out = run(g, job(cut, 5, 2), cut)
check("PROMPT_DIVERGED" in out and "diverges at 300 (100 tokens before its end)" in out, "a changed token inside the previous prompt is logged: " + out)
check("text_same False" in out, "different text is reported")

check(run(g, job(cut, 5, 1), cut) == "", "a first turn is not checked")
check(run(g, job(cut, 6, 2), cut) == "", "another conversation's history is not compared")

late = prev[:-1] + [9999]
check("diverges at 399 " not in run(g, job(late, 5, 2), late), "a one-token difference at the very end is below the threshold")

print("test_prompt_diverged: %d checks ok" % n)
