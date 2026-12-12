import os, sys, tempfile, threading, collections, types, random
os.environ["QE_DIAG_LOG"] = os.path.join(tempfile.mkdtemp(), "diag.log")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import app
from tokenizers import Tokenizer

TOK = "/home/aleksei/Projects/homelab/ai/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207/tokenizer.json"
if not os.path.exists(TOK):
    print("test_env_pin: skipped (no tokenizer)")
    sys.exit(0)

n = 0


def check(c, what):
    global n
    assert c, what
    n += 1


tok = Tokenizer.from_file(TOK)
G = app.Generator


def stub(**prof):
    s = types.SimpleNamespace(tok=tok, seg_lock=threading.Lock(), seg_cache=collections.OrderedDict(), seg_tokens=0,
                              gen_turns={}, im_start_user=tok.encode("<|im_start|>user", add_special_tokens=False).ids,
                              profile=types.SimpleNamespace(**prof), PIN_MARKERS=G.PIN_MARKERS,
                              im_start_user_text=G.im_start_user_text)
    s.encode = lambda t: G.encode(s, t)
    s.system_end = lambda i: G.system_end(s, i)
    s.env_pin_at = lambda t, i: G.env_pin_at(s, t, i)
    s.env_pin = lambda t, i: G.env_pin(s, t, i)
    s.pin_end = lambda i: G.pin_end(s, i)
    return s


rules = "".join(f"Rule {i}: keep the change small, run the tests before the commit, never touch generated files.\n" for i in range(900))
hexid = lambda r: "".join(r.choice("0123456789abcdef") for _ in range(32))


def prompt(path, date, user="Fix the failing test.", body=rules):
    env = ("Here is some useful information about the environment you are running in:\n<env>\n"
           f"  Working directory: {path}\n  Workspace root folder: {path}\n  Is directory a git repo: yes\n"
           "  Platform: linux\n</env>")
    return (f"<|im_start|>system\n{body}Today's date: {date}\n{env}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


r = random.Random(7)
base = "/home/aleksei/Projects/homelab/ai/broker/var/agents/worktrees/"
g = stub(is_glm=False, is_dsv4=False, is_gptoss=False, is_inkling=False)
pins, ids_l, hints = [], [], []
for k in range(12):
    t = prompt(base + hexid(r), "Sat Dec 12 2026", user=f"task {k}")
    ids = g.encode(t)
    ids.pin = g.env_pin(t, ids)
    pins.append(ids.pin)
    ids_l.append(ids)
    hints.append(ids.hint)
check(len(set(len(i[:i.hint]) for i in ids_l)) > 1, "the first-user hint differs between sessions (the old pin never matches)")
check(all(p > 0 for p in pins) and len(set(pins)) == 1, "the pin is the same length for every session: %r" % (pins,))
check(all(list(i[:pins[0]]) == list(ids_l[0][:pins[0]]) for i in ids_l), "the pinned prefix is identical across sessions")
check(pins[0] > 0.9 * min(hints), "the pin keeps the shared part (%d of %d)" % (pins[0], min(hints)))
check(all(g.pin_end(i) == pins[0] for i in ids_l), "pin_end gives the env pin")
check(all(g.system_end(i) == i.hint for i in ids_l), "system_end (first user turn) is unchanged")

t1 = prompt(base + hexid(r), "Sat Dec 12 2026")
t2 = prompt(base + hexid(r), "Sun Dec 13 2026")
i1, i2 = g.encode(t1), g.encode(t2)
p1, p2 = g.env_pin(t1, i1), g.env_pin(t2, i2)
check(p1 == p2 > 0 and list(i1[:p1]) == list(i2[:p2]), "sessions of two days share the pin (the date line is behind it)")

none = prompt(base + "x", "d").replace("Today's date:", "Date:").replace("Here is some useful information about the environment", "Info").replace("<env>", "[e]")
ni = g.encode(none)
check(g.env_pin(none, ni) == 0, "no marker: no env pin")
ni.pin = 0
check(g.pin_end(ni) == ni.hint, "no marker: the pin stays at the first user turn")

early = "<|im_start|>system\nUse <env> tags sparingly.\n" + rules + "<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
ei = g.encode(early)
check(g.env_pin(early, ei) == 0, "a marker word near the top of the prompt is not taken for the env block")

user_only = "<|im_start|>system\n" + rules + "<|im_end|>\n<|im_start|>user\nToday's date: x <env><|im_end|>\n<|im_start|>assistant\n"
ui = g.encode(user_only)
check(g.env_pin(user_only, ui) == 0, "markers in the user turn are not looked at")

for f in ("is_glm", "is_dsv4", "is_gptoss", "is_inkling"):
    gf = stub(**{f: True})
    check(gf.env_pin(t1, i1) == 0, f"{f}: no env pin")

print(f"test_env_pin: {n} of {n} checks pass")
