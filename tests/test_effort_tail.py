import collections
import os
import sys
import tempfile
import threading
import types

os.environ["QE_DIAG_LOG"] = os.path.join(tempfile.mkdtemp(), "diag.log")
os.environ.setdefault("QE_EFFORT_TAIL", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import app
from tokenizers import Tokenizer

M = "/home/aleksei/Projects/homelab/ai/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207"
if not os.path.exists(M + "/tokenizer.json"):
    print("test_effort_tail: skipped (no tokenizer)")
    sys.exit(0)
tok = Tokenizer.from_file(M + "/tokenizer.json")
tmpl = app.Template(M + "/chat_template.jinja")
G = app.Generator
s = types.SimpleNamespace(tok=tok, seg_lock=threading.Lock(), seg_cache=collections.OrderedDict(), seg_tokens=0, gen_turns={}, im_end_nl=[], marks=None)
enc = lambda t: G.encode(s, t)
n = 0


def check(c, what):
    global n
    assert c, what
    n += 1


tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": "does thing %d. " % i * 12,
                                           "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}} for i in range(40)]
sysmsg = "".join(f"Rule {i}: keep the change small and run the tests before committing.\n" for i in range(300))
msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "fix the bug"}]


def lcp(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def efforts(**kw):
    out = {}
    for e in ("low", "high", "xhigh"):
        out[e] = tmpl.render(msgs, tools, reasoning_effort=e, **kw)
    return out


old = efforts()
ids_old = {e: enc(t) for e, t in old.items()}
shared_old = lcp(ids_old["low"], ids_old["xhigh"])
check(shared_old < 30, "before: the effort levels share only %d tokens" % shared_old)
total = len(ids_old["low"])
check(total > 3000, "the test prompt is long: %d" % total)

new = {e: app.effort_tail(t) for e, t in old.items()}
ids_new = {e: enc(t) for e, t in new.items()}
shared_new = lcp(ids_new["low"], ids_new["xhigh"])
hint = ids_new["low"].hint
check(shared_new >= hint - 1 and hint > 0.9 * total - 100, "after: shared %d of %d, hint %d" % (shared_new, total, hint))
check(ids_new["low"].hint == ids_new["xhigh"].hint == ids_new["high"].hint, "the pin point is the same at every effort")
for e in old:
    t = new[e]
    check(t.count("Reasoning effort is set to %s." % e) == 1, "the sentence stays once: %s" % e)
    check(t.index("Reasoning effort") > t.index("Rule 299") and t.index("Reasoning effort") < t.index("<|im_start|>user"), "the effort sits after the system text, before the first user turn")
    check(t.endswith(old[e][old[e].index("<|im_start|>user"):]), "the conversation part is untouched")

nt = {e: tmpl.render(msgs, None, reasoning_effort=e) for e in ("low", "xhigh")}
nn = {e: app.effort_tail(t) for e, t in nt.items()}
check(not nn["low"].startswith("<|im_start|>system\nReasoning effort") and nn["low"].startswith("<|im_start|>system\n" + sysmsg[:20]), "no tools: the empty first block is gone")
check(lcp(enc(nn["low"]), enc(nn["xhigh"])) > 0.9 * len(enc(nn["low"])) - 100, "no tools: shared too")
off = tmpl.render(msgs, tools, enable_thinking=False)
check("Reasoning effort is set to off." in app.effort_tail(off) and app.effort_tail(off).endswith("<think></think>"), "off: moved, the generation prompt untouched")
check(app.effort_tail("<|im_start|>user\nhi<|im_end|>\n") == "<|im_start|>user\nhi<|im_end|>\n", "a text without the head is left alone")

app.EFFORT_TAIL = False
check(all(app.effort_tail(t) == t for t in old.values()), "off-switch: texts unchanged")
ids_off = enc(old["low"])
check(ids_off.hint == ids_old["low"].hint, "off-switch: the hint is the first user turn as before")
app.EFFORT_TAIL = True

two = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
t2 = app.effort_tail(tmpl.render(two, tools, reasoning_effort="high"))
check(t2.count("Reasoning effort") == 1 and t2.index("Reasoning effort") < t2.index("<|im_start|>user"), "a longer conversation: one sentence before the first user turn")
app.EFFORT_TAIL = True
gs = types.SimpleNamespace(im_end=tok.token_to_id("<|im_end|>"), system_end=lambda i: G.system_end(s, i))
for on in (True, False):
    app.EFFORT_TAIL = on
    ids_f = enc(app.effort_tail(tmpl.render(msgs, tools, reasoning_effort="high")))
    pos = G.first_user_end(gs, ids_f)
    check(pos > 0 and tok.decode(list(ids_f[ids_f.user_at:pos]), skip_special_tokens=False).startswith("<|im_start|>user\nfix the bug"), "first_user_end is the end of the first user message (tail %s)" % on)
app.EFFORT_TAIL = True
print("test_effort_tail: %d checks pass" % n)
