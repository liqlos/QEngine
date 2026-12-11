import argparse
import json
import re
import sys

import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--sessions", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--norm", action="store_true")
ap.add_argument("--mask", action="store_true")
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


LINEPFX = re.compile(r"^\d+: ?", re.M)


def norm_read(o):
    if not o.startswith("Read file "):
        return ""
    body = o.split("\n", 1)[1] if "\n" in o else ""
    return LINEPFX.sub("", body)


def fmt_call_spans(nm, inp):
    s = "<tool_call>\n<function=%s>\n" % nm
    spans = [(0, len(s))]
    if isinstance(inp, dict):
        for k, v in inp.items():
            if not isinstance(v, str):
                v = json.dumps(v, ensure_ascii=False)
            a = "<parameter=%s>\n" % k
            spans.append((len(s), len(s) + len(a)))
            s += a + v
            b = "\n</parameter>\n"
            spans.append((len(s), len(s) + len(b)))
            s += b
    e = "</function>\n</tool_call>"
    spans.append((len(s), len(s) + len(e)))
    s += e
    return s, spans


sessions = [json.loads(line) for line in open(a.sessions)]
texts, meta, skels = [], [], []
for si, s in enumerate(sessions):
    for ii, (kind, body, tc, x) in enumerate(s["items"]):
        if kind == "user":
            texts.append("<|im_start|>user\n" + (body or "")[:60000] + "<|im_end|>\n<|im_start|>assistant\n<think>\n")
            meta.append((si, ii, "u"))
        else:
            rs = tx = calls = ""
            cspans = []
            for t, b in body:
                if t == "r":
                    rs += b
                elif t == "t":
                    tx += b
                else:
                    cs, sp = fmt_call_spans(b[0], b[1])
                    cspans.append((len(calls), sp))
                    calls += cs + "\n"
            tail = tx + ("\n\n" if tx and calls else "") + calls
            reply = rs + "</think>" + tail if rs else tail
            base = (len(rs) + len("</think>") if rs else 0) + len(tx) + (2 if tx and calls else 0)
            skel = [(base + o + a, base + o + b) for o, sp in cspans for a, b in sp]
            texts.append(reply[:80000])
            meta.append((si, ii, "rq" if x["qw"] else "ro"))
            if x["qw"]:
                skels.append(skel)
            outs = "".join("<tool_response>\n%s\n</tool_response>\n" % o[:60000] for o in x["tool_out"])
            if a.norm:
                outs += "".join(norm_read(o[:60000]) + "\n" for o in x["tool_out"] if norm_read(o[:60000]))
            texts.append(outs)
            meta.append((si, ii, "o"))
print(len(texts), "texts", file=sys.stderr)
enc = tok.encode_batch(texts, add_special_tokens=False)
masks = []
sk_i = 0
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
        sk_i_cur = sk_i
        sk_i += 1
        tm = sessions[si]["items"][ii][2]
        if len(t) >= 16:
            recs.append((tm, nsess - 1, len(ctxbuf), len(t), roff))
            roff += len(t)
            reply_all.append(t)
            if a.mask:
                sk_i_use = sk_i_cur
                m = np.zeros(len(t), dtype=np.uint8)
                sp = sorted(skels[sk_i_use])
                j = 0
                for ti, (o0, o1) in enumerate(enc[i].offsets):
                    while j < len(sp) and sp[j][1] <= o0:
                        j += 1
                    if j < len(sp) and o1 > sp[j][0] and o0 < sp[j][1]:
                        m[ti] = 1
                masks.append(m)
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
if a.mask:
    np.concatenate(masks).tofile(a.out + "/mask.bin")
print(len(recs), "replies", file=sys.stderr)
