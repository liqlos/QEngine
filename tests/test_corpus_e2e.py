import ast
import atexit as real_atexit
import os
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import corpus_store  # noqa: E402

NAMES = {"_corpus_keep_tokens", "_corpus_flush", "_corpus_writer", "_corpus_init", "_corpus_add", "_corpus_feed_once",
         "_lk_shadow_feed"}
VARS = {"_corpus_buf", "_corpus_ready", "_LK_SHADOW", "_corpus_lock", "_corpus_io_lock"}


def load_app_corpus():
    src = open(os.path.join(HERE, "..", "server", "app.py")).read()
    keep = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name in NAMES:
            keep.append(n)
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in VARS for t in n.targets):
            keep.append(n)
    exit_hooks = []
    fake_atexit = types.SimpleNamespace(register=lambda f: exit_hooks.append(f))
    import threading as _th
    fake_threading = types.SimpleNamespace(Lock=_th.Lock, Thread=lambda target, daemon: types.SimpleNamespace(start=lambda: None))
    ns = {"os": os, "atexit": fake_atexit, "threading": fake_threading, "corpus_store": corpus_store}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "app_corpus", "exec"), ns)
    return ns, exit_hooks


class Engine:
    def __init__(self):
        self.added = []

    def add_corpus(self, ids):
        self.added.append(list(ids))


class Tok:
    def encode(self, txt, add_special_tokens=False):
        return types.SimpleNamespace(ids=[ord(c) for c in txt])


class Gen:
    def __init__(self):
        self.engine = Engine()
        self.tok = Tok()


class Job:
    def __init__(self, text, ids=()):
        self.text_all = text
        self.ids = list(ids)


fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


d = tempfile.mkdtemp(prefix="qe_corpus_e2e_")
cp = os.path.join(d, "replies.txt")
os.environ["QE_CORPUS_FILE"] = cp
os.environ["FLASH_CORPUS"] = "100000"
os.environ["FLASH_LK_SHADOW"] = "0"

old = [[i, i + 1, i + 2, i + 3] for i in range(0, 4000, 4)]
with open(cp, "w") as fh:
    fh.write("".join(",".join(map(str, x)) + "\n" for x in old))
orig = open(cp).read()

app, hooks = load_app_corpus()
g = Gen()
app["_corpus_init"](g)
check(len(g.engine.added) == len(old), "run 1: the previous file is loaded at start")
check(len(hooks) == 1, "run 1: an exit hook is registered")
app["_corpus_init"](g)
check(len(g.engine.added) == len(old), "init is once")

j1 = Job("hello")
app["_corpus_feed_once"](j1, g)
app["_corpus_feed_once"](j1, g)
check(len(g.engine.added) == len(old) + 1, "a reply is fed once")
j2 = Job("")
app["_corpus_add"](j2, g, [7, 8, 9])
app["_corpus_feed_once"](j2, g)
check(len(g.engine.added) == len(old) + 2 and g.engine.added[-1] == [7, 8, 9], "a reply fed by ids is not fed again from its text")
j3 = Job("skip", ids=[1])
j3.ids = types.SimpleNamespace(mm=True)
app["_corpus_feed_once"](j3, g)
check(len(g.engine.added) == len(old) + 2, "multimodal replies are not fed")

app["_corpus_flush"](False)
check(os.path.exists(cp + ".cur") and open(cp).read() == orig, "periodic flush writes .cur, the file is untouched")

app2, hooks2 = load_app_corpus()
g2 = Gen()
app2["_corpus_init"](g2)
check(len(g2.engine.added) == len(old) + 2, "crash (no clean stop): the restart loads the file and .cur")
check(g2.engine.added[-1] == [7, 8, 9] and g2.engine.added[0] == old[0], "crash: order is old file then new answers")
check(open(cp).read() == orig, "crash: the long file is intact")
app2["_corpus_add"](Job(""), g2, [5, 5])
app2["_corpus_flush"](True)
lines = open(cp).read().splitlines()
check(len(lines) == len(old) + 3, "clean stop: the file holds old + crashed-run + new answers (%d)" % len(lines))
check(not os.path.exists(cp + ".cur"), "clean stop: .cur is gone")
check(lines[-1] == "5,5" and lines[0] == "0,1,2,3", "clean stop keeps order")
check(os.path.exists(cp + ".bak"), "clean stop keeps the previous run as .bak")

app3, _ = load_app_corpus()
g3 = Gen()
app3["_corpus_init"](g3)
check(len(g3.engine.added) == len(old) + 3, "reload after a clean stop sees everything")

os.environ["QE_CORPUS_KEEP_TOKENS"] = "40"
app4, _ = load_app_corpus()
g4 = Gen()
app4["_corpus_init"](g4)
app4["_corpus_add"](Job(""), g4, [1, 2, 3])
app4["_corpus_flush"](True)
lines = open(cp).read().splitlines()
check(sum(ln.count(",") + 2 for ln in lines) <= 40 and lines[-1] == "1,2,3", "keep cap trims the oldest, newest stays")

with open(cp + ".cur", "w") as fh:
    fh.write("9,9,9\n7,7")
app5, _ = load_app_corpus()
g5 = Gen()
app5["_corpus_init"](g5)
check(g5.engine.added[-1] == [9, 9, 9], "a torn tail line of .cur is ignored at load")
if fails:
    sys.exit(1)
print("test_corpus_e2e: ok")
