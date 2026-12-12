#!/usr/bin/env python3
"""The scripted replies of the fake engine: token ids from the real tokenizer plus a catalog the client checks replies against.
usage: make_scripts.py MODEL_DIR OUT_DIR"""
import json
import os
import random
import sys

from tokenizers import Tokenizer

EOS = "<|im_end|>"


def build(model_dir, out_dir, n_text=40, n_tool=40, seed=7):
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    rng = random.Random(seed)
    scripts, catalog = [], []
    tools = [("Bash", lambda r: {"command": "ls -la /tmp/w%d" % r.randint(0, 999), "description": "list dir %d" % r.randint(0, 99)}),
             ("Read", lambda r: {"filePath": "/repo/src/mod%d.py" % r.randint(0, 99), "offset": r.randint(0, 50)}),
             ("Edit", lambda r: {"filePath": "/repo/a%d.txt" % r.randint(0, 9), "oldString": "foo %d" % r.randint(0, 9), "newString": "bar\nbaz %d" % r.randint(0, 9)}),
             ("Grep", lambda r: {"pattern": "def f%d\\(" % r.randint(0, 99), "path": "/repo"})]
    for i in range(n_text):
        words = " ".join("S%dw%d" % (i, j) for j in range(rng.choice([6, 25, 60, 200] if i % 7 else [900])))
        think = "think %d " % i + " ".join("t%d" % j for j in range(rng.randint(2, 30)))
        text = "%s\n</think>\n\nS%d: %s" % (think, i, words)
        scripts.append(text + EOS)
        catalog.append({"id": len(catalog), "kind": "text", "content": "S%d: %s" % (i, words)})
    for i in range(n_tool):
        name, mk = tools[i % len(tools)]
        args = mk(rng)
        body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in args.items())
        text = "call %d\n</think>\n\n<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (i, name, body)
        scripts.append(text + EOS)
        catalog.append({"id": len(catalog), "kind": "tool", "name": name, "args": {k: str(v) for k, v in args.items()}})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scripts.txt"), "w") as f:
        for s in scripts:
            ids = tok.encode(s, add_special_tokens=False).ids
            f.write(",".join(map(str, ids)) + "\n")
    json.dump(catalog, open(os.path.join(out_dir, "catalog.json"), "w"))
    return len(scripts)


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2]))
