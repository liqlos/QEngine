import argparse
import json
import sys

import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--sessions", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = Tokenizer.from_file(a.tokenizer)
tok.no_truncation()
end_think = tok.token_to_id("</think>")


def fmt_call(nm, inp):
    s = "<tool_call>\n<function=%s>\n" % nm
    if isinstance(inp, dict):
        for k, v in inp.items():
            if not isinstance(v, str):
                v = json.dumps(v, ensure_ascii=False)
            s += "<parameter=%s>\n%s\n</parameter>\n" % (k, v)
    s += "</function>\n</tool_call>"
    return s


sessions = [json.loads(line) for line in open(a.sessions)]
texts, meta = [], []
for si, s in enumerate(sessions):
    for ii, (kind, body, tc, x) in enumerate(s["items"]):
        if kind == "user":
            texts.append("<|im_start|>user\n" + (body or "")[:60000] + "<|im_end|>\n<|im_start|>assistant\n<think>\n")
            meta.append((si, ii, "u"))
        else:
            rs = tx = calls = ""
            for t, b in body:
                if t == "r":
                    rs += b
                elif t == "t":
                    tx += b
                else:
                    calls += fmt_call(b[0], b[1]) + "\n"
            tail = tx + ("\n\n" if tx and calls else "") + calls
            reply = rs + "</think>" + tail if rs else tail
            texts.append(reply[:80000])
            meta.append((si, ii, "rq" if x["qw"] else "ro"))
            texts.append("".join("<tool_response>\n%s\n</tool_response>\n" % o[:60000] for o in x["tool_out"]))
            meta.append((si, ii, "o"))
print(len(texts), "texts", file=sys.stderr)
enc = tok.encode_batch(texts, add_special_tokens=False)
ids = [e.ids for e in enc]
recs, reply_all, allctx = [], [], []
cur, ctxbuf, roff, nsess = -1, [], 0, 0
for i, (si, ii, k) in enumerate(meta):
    if si != cur:
        if cur >= 0:
            allctx.append(np.array(ctxbuf, dtype=np.int32))
        cur, ctxbuf = si, []
        nsess += 1
    t = ids[i]
    if k == "rq":
        tm = sessions[si]["items"][ii][2]
        if len(t) >= 16:
            recs.append((tm, nsess - 1, len(ctxbuf), len(t), roff))
            roff += len(t)
            reply_all.append(t)
        ctxbuf.extend(t[t.index(end_think) + 1:] if end_think in t else t)
    else:
        ctxbuf.extend(t)
allctx.append(np.array(ctxbuf, dtype=np.int32))
off = np.cumsum([0] + [len(x) for x in allctx])
np.concatenate(allctx).tofile(a.out + "/ctx.bin")
np.array([x for r in reply_all for x in r], dtype=np.int32).tofile(a.out + "/rep.bin")
with open(a.out + "/recs.tsv", "w") as f:
    f.write("%d\n" % len(allctx))
    for o in off[:-1]:
        f.write("%d\n" % o)
    for r in sorted(recs):
        f.write("%d %d %d %d %d\n" % r)
print(len(recs), "replies", file=sys.stderr)
