import os, sys, tempfile, threading, collections, types, random, array, time
os.environ.setdefault("QE_DIAG_LOG", os.path.join(tempfile.mkdtemp(), "diag.log"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import app
from tokenizers import Tokenizer
TOK = "/home/aleksei/Projects/homelab/ai/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207/tokenizer.json"
if not os.path.exists(TOK):
    print("test_encode_concurrent: skipped (no tokenizer)")
    sys.exit(0)
tok = Tokenizer.from_file(TOK)
G = app.Generator
def stub():
    s = types.SimpleNamespace(tok=tok, seg_lock=threading.Lock(), seg_cache=collections.OrderedDict(), seg_tokens=0,
        gen_turns=collections.OrderedDict(), gen_turn_tokens=0, im_start=tok.token_to_id("<|im_start|>"),
        im_end_nl=tok.encode("<|im_end|>\n", add_special_tokens=False).ids, im_end=tok.token_to_id("<|im_end|>"),
        im_start_user=tok.encode("<|im_start|>user", add_special_tokens=False).ids)
    s.encode = lambda t: G.encode(s, t)
    s.remember_turn = lambda p, o: G.remember_turn(s, p, o)
    return s
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 8
r0 = random.Random(seed)
words = ["alpha","beta","gamma","delta","def","return","x","\n","  ","foo(","bar)","=","1","22"]
def txt(r, n): return " ".join(r.choice(words) for _ in range(n))
replies = []
for i in range(60):
    body = txt(r0, r0.choice([20, 200, 1500]))
    replies.append(body)
users = [txt(r0, r0.choice([10, 300])) for _ in range(60)]
def gen_ids(r, text):
    cuts = sorted(r.sample(range(1, len(text)), min(len(text) - 1, r.choice([0, 3, 40])))) if len(text) > 2 else []
    out = []; last = 0
    for c in cuts + [len(text)]:
        out += tok.encode(text[last:c], add_special_tokens=False).ids; last = c
    return out
s = stub()
bad = []; stop = time.time() + secs; count = [0]
def worker(w):
    r = random.Random(seed * 100 + w)
    while time.time() < stop and not bad:
        hist = "<|im_start|>system\nS%d<|im_end|>\n" % r.randrange(3)
        for t in range(r.randrange(1, 8)):
            hist += "<|im_start|>user\n%s<|im_end|>\n" % r.choice(users)
            head = hist + "<|im_start|>assistant\n"
            ids = s.encode(head)
            count[0] += 1
            if tok.decode(list(ids), skip_special_tokens=False) != head:
                bad.append(("prompt", head[-200:], len(ids))); return
            body = r.choice(replies)
            out = gen_ids(r, body)
            hs = array.array("i", ids)
            s.remember_turn(hs, out)
            hist += "<|im_start|>assistant\n%s<|im_end|>\n" % body
        full = s.encode(hist); count[0] += 1
        if tok.decode(list(full), skip_special_tokens=False) != hist:
            bad.append(("final", hist[-300:], len(full))); return
th = [threading.Thread(target=worker, args=(w,)) for w in range(int(sys.argv[3]) if len(sys.argv) > 3 else 8)]
[t.start() for t in th]; [t.join() for t in th]
assert not bad, bad[:2]
assert count[0] > 500
print("test_encode_concurrent: ok (%d encodes)" % count[0])
