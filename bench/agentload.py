#!/usr/bin/env python3
"""Agent-load goodput harness for QEngine: solved tasks per hour at unchanged quality, not tok/s.

ATTACHES to an already running OpenAI-compatible server at --url. It NEVER starts, stops or
restarts a container or a server: no docker, no GPU work, no server lifecycle. --image / --env /
--mount / --args / --gpus / --port exist only to RECORD which served config a result belongs to
(--port also builds the default --url); they are printed into the result JSON and never executed.
Start the server yourself, once, and leave it running (see docs/BENCH-AGENTLOAD.md).

usage:
  python3 bench/agentload.py --help
  python3 bench/agentload.py --self-test                     # no server, no network, no GPU
  python3 bench/agentload.py --name a8 --slots 8 --tasks 24 --url http://127.0.0.1:18070
  python3 bench/agentload.py --compare results/off.json results/on.json

Writes <out>/<name>.json (schema family of bench/w64/ab.py) and <out>/<name>.md.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DOCS_DEFAULT = os.path.join(REPO, "docs")
CHARS_PER_TOKEN = 4.0            # estimate only: the server reports the real prompt_tokens
FENCE = chr(96) * 3              # three backticks, built without writing a backtick in source
DEFAULT_ARGS = "--max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0"
TASK_TYPES = ("retrieval", "edits", "copy", "jsonschema", "fixfunc")

SYS = (
    "You are a coding agent working inside a repository checkout. Tools: search_files(query, path), "
    "grep(pattern, path), read_file(path, offset, limit), edit_file(path, old, new), "
    "run_tests(node_id). When the request asks for one JSON object, answer with that object and "
    "nothing else. When it asks for code, answer with the code and nothing else."
)


# ---------------------------------------------------------------- small helpers

def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def est_tokens(text):
    return int(round(len(text) / CHARS_PER_TOKEN))


def rnd(x, n=3):
    return None if x is None else round(x, n)


def pct(xs, q):
    """Percentile by linear interpolation over the order statistics (see the doc)."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return rnd(xs[0], 4)
    i = (len(xs) - 1) * q
    lo = int(math.floor(i))
    hi = min(lo + 1, len(xs) - 1)
    return rnd(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 4)


def snippet(text, n=160):
    return re.sub(r"\s+", " ", (text or ""))[:n]


def strip_fence(text):
    """Reply -> the inside of its last fenced block when it has one, else the reply."""
    lines = text.replace("\r\n", "\n").split("\n")
    open_i = None
    close_i = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith(FENCE):
            if open_i is None:
                open_i = i
            elif close_i is None:
                close_i = i
    if open_i is not None:
        end = close_i if close_i is not None else len(lines)
        return "\n".join(lines[open_i + 1:end])
    return text


def norm_block(text):
    """Formatting-tolerant comparison form: outer blanks dropped, one wrapping fence dropped,
    trailing blanks per line dropped. Text inside a line is compared byte for byte."""
    lines = strip_fence(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(line.rstrip() for line in lines)


def extract_json(text):
    """(obj, why): the last balanced top-level JSON object in the reply, parsed."""
    cands = []
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    cands.append(text[start:i + 1])
                    start = None
    why = "no JSON object in the reply"
    for cand in reversed(cands):
        try:
            return json.loads(cand), ""
        except Exception as exc:                      # noqa: BLE001 - any parse error is a check failure
            why = "the JSON object does not parse: %r" % (exc,)
    if cands:
        why = "none of the %d JSON objects parses" % len(cands)
    return None, why


def subset_match(got, want):
    """(ok, why): every wanted key/value is present and equal; wanted dicts may be subsets."""
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return False, "want an object, got %s" % type(got).__name__
        for key, val in want.items():
            if key not in got:
                return False, "missing key %r" % key
            ok, why = subset_match(got[key], val)
            if not ok:
                return False, "%s.%s" % (key, why)
        return True, ""
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return False, "want a list of %d, got %r" % (len(want), got)
        for i, val in enumerate(want):
            ok, why = subset_match(got[i], val)
            if not ok:
                return False, "[%d].%s" % (i, why)
        return True, ""
    if got != want:
        return False, "got %r, want %r" % (got, want)
    return True, ""


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)


def norm_line(text):
    """A whole answer line: stripped, surrounding backticks removed, inner text untouched."""
    return text.strip().strip(chr(96)).strip()


# ---------------------------------------------------------------- corpus (the long prompt)

def para_chunks(text):
    return [p for p in text.split("\n\n") if p.strip()]


def fenced_blocks(text):
    """(start, body) of every fenced block of 12..40 lines whose first line is unique in text."""
    out = []
    for m in re.finditer(re.escape(FENCE) + r"[A-Za-z0-9_+.-]*\n(.*?)" + re.escape(FENCE), text, re.S):
        body = m.group(1)
        lines = body.split("\n")
        while lines and not lines[-1].strip():
            lines.pop()
        if 12 <= len(lines) <= 40:
            first = body.split("\n")[0].strip()
            if first and text.count(first) == 1:
                out.append((m.start(), body))
    return out


def pick_block(text):
    """The copy task target: the first suitable fenced block in text, or None."""
    blocks = fenced_blocks(text)
    return blocks[0][1] if blocks else None


def head_chunk(text, budget):
    """The first paragraphs of a file up to ~budget characters, never cut inside a paragraph."""
    buf, n = [], 0
    for para in para_chunks(text):
        buf.append(para)
        n += len(para) + 2
        if n >= budget:
            break
    return "\n\n".join(buf).strip()


def window_chunk(text, pos, budget):
    """Paragraphs from ~400 characters before pos, so the fenced block that starts there is inside."""
    start = max(0, pos - 400)
    cut = text.find("\n\n", start)
    if cut >= 0:
        start = cut + 2
    return head_chunk(text[start:], budget)


def build_corpus(docs_dir, want_tokens):
    """~want_tokens of markdown from the repository docs, deterministic, plus 3 needle markers."""
    paths = sorted(os.path.join(docs_dir, n) for n in os.listdir(docs_dir)
                   if n.endswith(".md") and os.path.isfile(os.path.join(docs_dir, n)))
    if not paths:
        raise SystemExit("no *.md under --docs %r" % docs_dir)
    target = int(want_tokens * CHARS_PER_TOKEN)
    budget = max(2000, target // max(1, min(len(paths), 8)))
    infos = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                body = fh.read()
        except OSError:
            continue
        infos.append((os.path.relpath(path, REPO), body, fenced_blocks(body)))
    parts, used, has_block = [], [], False
    for rel, body, blocks in infos:
        chunk = head_chunk(body, budget)
        if not has_block:
            if fenced_blocks(chunk):
                has_block = True
            elif blocks:                      # this file's head has no code block: take a window
                cand = window_chunk(body, blocks[0][0], budget)
                if fenced_blocks(cand):
                    chunk, has_block = cand, True
        if len(chunk) < 400:
            continue
        used.append(rel)
        parts.append([rel, chunk])
        if sum(len(p[1]) for p in parts) >= target and has_block:
            break
    if len(parts) < 3:
        raise SystemExit("too little text under --docs %r for a %d-token prompt" % (docs_dir, want_tokens))
    needles = []
    anchors = []
    for cand in (1, len(parts) // 2, len(parts) - 1, 0, 2, len(parts) - 2):
        if 0 <= cand < len(parts) and cand not in anchors:
            anchors.append(cand)
        if len(anchors) == 3:
            break
    for i, j in enumerate(anchors):
        rel = parts[j][0]
        token = "QE" + hashlib.sha256(("%s|%d" % (rel, i)).encode("utf-8")).hexdigest()[:10].upper()
        paras = parts[j][1].split("\n\n")
        at = min(2, len(paras))
        paras.insert(at, "<!-- QE-NEEDLE-%d %s -->" % (i + 1, token))
        parts[j][1] = "\n\n".join(paras)
        needles.append({"i": i + 1, "token": token, "file": rel, "para": at})
    text = "\n\n".join(("===== %s =====\n\n%s" % (p[0], p[1])) for p in parts)
    block = pick_block(text)
    if block is None:
        raise SystemExit("no 12..40-line fenced block under --docs %r: the copy task needs one" % docs_dir)
    n_headers = sum(1 for line in text.split("\n") if line.startswith("===== "))
    return {
        "docs_dir": docs_dir,
        "files": used,
        "first_file": used[0],
        "last_file": used[-1],
        "text": text,
        "chars": len(text),
        "est_tokens": est_tokens(text),
        "sha256": sha256(text),
        "needles": needles,
        "n_headers": n_headers,
        "block": {"anchor": block.split("\n")[0].strip(), "text": block,
                  "lines": len(block.split("\n")), "sha256": sha256(norm_block(block))},
    }


# ---------------------------------------------------------------- edit / code fixtures

TRUNC = ("        if limit is not None and len(v) > limit:\n"
         "            v = v[:limit]\n")


def code_target(blocks=12, seed=1):
    """The patch target: repeating helpers, one of them called by the next one."""
    out = []
    for i in range(blocks):
        head = "def step_%d_%d(rows, limit=None):\n" % (seed, i)
        doc = '    """Normalise batch %d.%d: trim, drop empty, keep the input order."""\n' % (seed, i)
        body = ("    out = []\n"
                "    for r in rows:\n"
                "        if not r:\n"
                "            continue\n"
                "        v = r.strip()\n"
                + TRUNC +
                "        out.append(v.lower())\n")
        if i == 6:
            body = "    prev = step_%d_5(rows)\n" % seed + body
        out.append(head + doc + body + "    return out\n\n\n")
    return "".join(out)


def patch_rename(text, old="step_1_5", new="clean_rows"):
    return text.replace(old, new)


def patch_untruncate(text):
    return text.replace(TRUNC, "")


BUGGY = (
    "def top_k(counts, k):\n"
    '    """Return the k most frequent keys, ties broken by the key ascending, as [(key, n), ...]."""\n'
    "    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
    "    return items[:k - 1]\n"
)
BUGGY_LINE = "    return items[:k - 1]"
FIXED_LINE = "    return items[:k]"
FUNC_CASES = [
    [{"a": 3, "b": 1, "c": 1, "d": 2}, 2],
    [{"a": 1, "b": 1, "c": 5}, 2],
    [{"x": 2, "y": 2, "z": 2, "w": 9}, 4],
    [{"p": 7, "q": 7}, 5],
]


def top_k_ref(counts, k):
    """The reference the model function must match on FUNC_CASES (computed in-process).
    Pairs are returned as lists: JSON cannot carry tuples, so the comparison must not."""
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [list(item) for item in items[:k]]



# ---------------------------------------------------------------- checks (judge-free)

def diff_lines(a, b):
    """How many lines of a and b differ (for the failure detail only)."""
    la, lb = a.split("\n"), b.split("\n")
    n = 0
    for i in range(max(len(la), len(lb))):
        if (la[i] if i < len(la) else None) != (lb[i] if i < len(lb) else None):
            n += 1
    return n


def chk_json_tool(want):
    """The reply must contain a JSON object whose wanted keys/values are all present and equal."""
    def check(reply):
        obj, why = extract_json(reply)
        if obj is None:
            return False, why
        ok, why = subset_match(obj, want)
        if not ok:
            return False, "the JSON does not match: " + why
        return True, ""
    return check


def chk_patch(target_text, want_text, path):
    """The reply's {"old","new"} must apply as a global string replacement and give want_text."""
    def check(reply):
        obj, why = extract_json(reply)
        if obj is None:
            return False, why
        old, new = obj.get("old"), obj.get("new")
        if not isinstance(old, str) or not old:
            return False, "field old is missing or not a non-empty string"
        if not isinstance(new, str):
            return False, "field new is missing or not a string"
        if old not in target_text:
            return False, "the patch does not apply: old is not in %s" % path
        got = target_text.replace(old, new)
        if sha256(got) != sha256(want_text):
            return False, "hash mismatch after applying the patch (%d lines differ from the expected %s)" % (
                diff_lines(got, want_text), path)
        return True, ""
    return check


def chk_verbatim(want_block):
    """Normalised byte equality with the code block taken from the excerpt."""
    must = norm_block(want_block)

    def check(reply):
        got = norm_block(reply)
        if not got:
            return False, "empty reply"
        if got == must:
            return True, ""
        return False, "not the same text after normalisation: %d lines vs %d expected" % (
            len(got.split("\n")), len(must.split("\n")))
    return check


def chk_strict_json(want):
    """The whole reply must be one JSON object (a fence wrapping it is tolerated)."""
    def check(reply):
        text = reply.strip()
        if not text:
            return False, "empty reply"
        if text.startswith(FENCE):
            text = strip_fence(text).strip()
        try:
            obj = json.loads(text)
        except Exception as exc:                       # noqa: BLE001 - strict form requested
            return False, "the reply is not exactly one JSON object (%s): %s" % (
                snippet(str(exc), 80), snippet(text, 80))
        ok, why = subset_match(obj, want)
        if not ok:
            return False, "the JSON does not match: " + why
        return True, ""
    return check


def chk_final(want_line):
    """The required line must appear verbatim as a whole line; the reply may carry prose."""
    def check(reply):
        for line in reply.split("\n"):
            if norm_line(line) == want_line:
                return True, ""
        return False, "the exact line %r is not present as a whole line" % want_line
    return check


EXEC_DRIVER = (
    "import importlib.util, json, sys\n"
    "spec = importlib.util.spec_from_file_location('cand', sys.argv[1])\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(mod)\n"
    "cases = json.loads(sys.argv[2])\n"
    "out = []\n"
    "for c in cases:\n"
    "    out.append(mod.top_k(c[0], c[1]))\n"
    "sys.stdout.write('@@' + json.dumps(out))\n"
)


def run_func_cases(code, cases, expected, scratch):
    """Run the model function in an isolated subprocess on fixed inputs; compare outputs."""
    os.makedirs(scratch, exist_ok=True)
    path = os.path.join(scratch, "cand_%d_%d.py" % (threading.get_ident(), time.time_ns() % 100000000))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(code + "\n")
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONHASHSEED": "0",
           "PYTHONDONTWRITEBYTECODE": "1", "HOME": scratch}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", EXEC_DRIVER, path, json.dumps(cases)],
                           capture_output=True, text=True, timeout=20, env=env, cwd=scratch)
    except subprocess.TimeoutExpired:
        return False, "the function did not finish in 20 s"
    except OSError as exc:
        return False, "could not run the sandboxed python: %r" % (exc,)
    if p.returncode != 0:
        tail = (p.stderr.strip().splitlines() or [""])[-1]
        return False, "the function raised: %s" % snippet(tail, 140)
    i = p.stdout.find("@@")
    if i < 0:
        return False, "no result from the sandboxed run: %s" % snippet(p.stdout + p.stderr, 140)
    try:
        got = json.loads(p.stdout[i + 2:])
    except Exception as exc:                          # noqa: BLE001
        return False, "unreadable result: %r" % (exc,)
    if got != expected:
        return False, "wrong outputs on the fixed inputs: got %s, want %s" % (
            snippet(json.dumps(got), 120), snippet(json.dumps(expected), 120))
    return True, ""


def chk_func(cases, expected, scratch, no_exec=False):
    """The reply must parse, define top_k, and (unless --no-exec) reproduce the reference outputs."""
    def check(reply):
        code = strip_fence(reply).strip()
        if not code:
            return False, "empty reply"
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, "the reply does not parse: %s" % exc
        names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if "top_k" not in names:
            return False, "no top_k function in the reply (defined: %s)" % (sorted(names) or "none")
        if no_exec:
            if FIXED_LINE.strip() not in code:
                return False, "--no-exec mode: the corrected line %r is absent" % FIXED_LINE.strip()
            return True, ""
        return run_func_cases(code, cases, expected, scratch)
    return check


# ---------------------------------------------------------------- task templates

LONG = (
    "Repository documentation excerpt, %d bytes, %d files. Each file starts with a line "
    "`===== docs/<name> =====`; the files are in this order.\n\n%s\n\n"
    "Request: the excerpt contains three marker lines of the form `<!-- QE-NEEDLE-<n> <TOKEN> -->`. "
    "Find the first one and call search_files: the exact marker token as `query`, the path from "
    "the header of the file the marker sits in as `path`.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"tool": "search_files", "args": {"query": "<the token>", "path": "<the file>"}, "why": "<one sentence>"}'
)

PATCH = (
    "Next step: the file we are patching is below.\n\n"
    + FENCE + "python\n" + "%s" + "\n" + FENCE + "\n\n"
    "Change: rename the helper `step_1_5` to `clean_rows` everywhere (its definition and "
    "every call site); change nothing else, not a byte.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"old": "<exact text to replace>", "new": "<replacement>", "why": "<one sentence>"}\n'
    "The pair is applied to the whole file as a plain string replacement (every occurrence of old)."
)

T3_RETRIEVAL = (
    "Next: call `grep` over the same excerpt. Find the marker line `QE-NEEDLE-2`.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"tool": "grep", "args": {"pattern": "<the token of QE-NEEDLE-2>", "path": "<its file>"}, '
    '"why": "<one sentence>"}'
)

T3_EDITS = (
    "Next: on the file as it is after the rename, delete the two lines that truncate a value to "
    "`limit` (the `if limit is not None and len(v) > limit:` line and the "
    "`v = v[:limit]` line) everywhere; keep every other byte, including the blank lines.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"old": "<exact text to remove, including the newlines>", "new": "", "why": "<one sentence>"}'
)

T3_COPY = (
    "Next: reproduce verbatim one fenced code block of the excerpt, the one whose first line is "
    "exactly:\n\n%s\n\nAnswer with the block lines only: same lines, same order, same text, no "
    "commentary, no code fences."
)

T3_JSONSCHEMA = (
    "Next: answer about the excerpt with exactly one JSON object and nothing else:\n"
    '{"files": <how many `===== <path> =====` headers the excerpt has>, '
    '"needles": <how many QE-NEEDLE marker lines>, '
    '"first_file": "<path from the first header>", "last_file": "<path from the last header>", '
    '"all_needles": ["<token 1>", "<token 2>", "<token 3>"]}\n'
    "The tokens go in the order their marker lines appear in the excerpt."
)

T3_FIXFUNC = (
    "The test `tests/test_norm.py::test_top_k` fails. The function under test:\n\n"
    + FENCE + "python\n" + BUGGY + FENCE + "\n\n"
    "File: pkg/norm.py. Answer with exactly one JSON object and nothing else:\n"
    '{"tool": "edit_file", "args": {"path": "pkg/norm.py", "old": "<the exact buggy line>", '
    '"new": "<the corrected line>"}, "why": "<one sentence>"}'
)

T4_FINAL = (
    "Final step: answer with exactly one line and nothing else:\n"
    "FINAL: <token of QE-NEEDLE-1> <token of QE-NEEDLE-2> <token of QE-NEEDLE-3>\n"
    "The three marker tokens, in the order their marker lines appear in the excerpt."
)

T4_FUNC = (
    "Now output the corrected function only: `top_k`, same signature, no imports, no tests, "
    "no prose, no code fences."
)


def turn(tid, prompt, need_tokens, check, expect):
    return {"id": tid, "prompt": prompt, "need_tokens": need_tokens, "check": check, "expect": expect}


def build_task(ttype, idx, corpus, cfg, scratch):
    """One multi-turn task: long prompt, short edit, JSON/tool turn, final answer turn."""
    needles = corpus["needles"]
    tokens = [n["token"] for n in needles]
    files = [n["file"] for n in needles]
    target = code_target()
    renamed = patch_rename(target)
    turns = [
        turn("t1_search", LONG % (corpus["chars"], len(corpus["files"]), corpus["text"]), 400,
             chk_json_tool({"tool": "search_files",
                            "args": {"query": tokens[0], "path": files[0]}}),
             json.dumps({"tool": "search_files",
                         "args": {"query": tokens[0], "path": files[0]},
                         "why": "the first marker line sits in that file"})),
        turn("t2_patch", PATCH % target, 800,
             chk_patch(target, renamed, "pkg/steps.py"),
             json.dumps({"old": "step_1_5", "new": "clean_rows",
                         "why": "renamed the helper at its definition and its call site"})),
    ]
    if ttype == "retrieval":
        turns.append(turn("t3_grep", T3_RETRIEVAL, 400,
                          chk_json_tool({"tool": "grep",
                                         "args": {"pattern": tokens[1], "path": files[1]}}),
                          json.dumps({"tool": "grep",
                                      "args": {"pattern": tokens[1], "path": files[1]},
                                      "why": "the second marker line sits in that file"})))
    elif ttype == "edits":
        turns.append(turn("t3_untruncate", T3_EDITS, 700,
                          chk_patch(renamed, patch_untruncate(renamed), "pkg/steps.py"),
                          json.dumps({"old": TRUNC, "new": "",
                                      "why": "dropped both truncation lines everywhere"})))
    elif ttype == "copy":
        turns.append(turn("t3_copy", T3_COPY % corpus["block"]["anchor"], 1400,
                          chk_verbatim(corpus["block"]["text"]), corpus["block"]["text"]))
    elif ttype == "jsonschema":
        want = {"files": corpus["n_headers"], "needles": len(needles),
                "first_file": corpus["first_file"], "last_file": corpus["last_file"],
                "all_needles": tokens}
        turns.append(turn("t3_json", T3_JSONSCHEMA, 400, chk_strict_json(want), json.dumps(want)))
    elif ttype == "fixfunc":
        turns.append(turn("t3_edit_json", T3_FIXFUNC, 500,
                          chk_json_tool({"tool": "edit_file",
                                         "args": {"path": "pkg/norm.py", "old": BUGGY_LINE,
                                                  "new": FIXED_LINE}}),
                          json.dumps({"tool": "edit_file",
                                      "args": {"path": "pkg/norm.py", "old": BUGGY_LINE,
                                               "new": FIXED_LINE},
                                      "why": "the slice was off by one"})))
    else:
        raise SystemExit("unknown task type %r" % ttype)
    if ttype == "fixfunc":
        expected = [top_k_ref(counts, k) for counts, k in FUNC_CASES]
        turns.append(turn("t4_func", T4_FUNC, 900,
                          chk_func(FUNC_CASES, expected, os.path.join(scratch, "exec"),
                                   cfg.get("no_exec", False)),
                          BUGGY.replace(BUGGY_LINE, FIXED_LINE)))
    else:
        want_line = "FINAL: %s %s %s" % (tokens[0], tokens[1], tokens[2])
        turns.append(turn("t4_final", T4_FINAL, 200, chk_final(want_line), want_line))
    for t in turns:
        t["max_tokens"] = max(64, min(int(t["need_tokens"]), int(cfg["max_tokens"])))
    return {"task_id": idx, "type": ttype, "turns": turns,
            "meta": {"needles": tokens, "files": files,
                     "block_sha256": corpus["block"]["sha256"],
                     "patch_sha256": sha256(renamed)}}



# ---------------------------------------------------------------- HTTP client (OpenAI API, streaming)

def fetch_json(url, path, timeout=10):
    try:
        r = requests.get(url + path, timeout=timeout)
        if r.status_code != 200:
            return None, "HTTP %d" % r.status_code
        return r.json(), ""
    except Exception as exc:                          # noqa: BLE001 - the server may not be up yet
        return None, repr(exc)


def wait_server(cfg):
    """Wait (never start) for an already running server; --wait bounds the wait."""
    t0 = time.time()
    why = "no answer"
    while time.time() - t0 < cfg["wait"]:
        data, why = fetch_json(cfg["url"], "/v1/models", timeout=5)
        if data is not None:
            return data, ""
        time.sleep(3)
    return None, why


def stream_chat(cfg, messages, max_tokens, tag):
    """One streaming chat completion: client timings plus the server timings block."""
    body = {"model": cfg["model"], "messages": messages, "max_tokens": max_tokens,
            "temperature": cfg["temperature"], "stream": True,
            "stream_options": {"include_usage": True}}
    if cfg["thinking"] == "on":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    elif cfg["thinking"] == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.time()
    stamps, chunks = [], []
    usage = tim = finish = None
    try:
        with requests.post(cfg["url"] + "/v1/chat/completions", json=body, stream=True,
                           timeout=(10, cfg["timeout"])) as r:
            if r.status_code != 200:
                return {"tag": tag, "max_tokens": max_tokens, "status": r.status_code,
                        "error": "HTTP %d: %s" % (r.status_code, snippet(r.text, 300)),
                        "e2e_s": rnd(time.time() - t0)}
            for raw in r.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except Exception:                     # noqa: BLE001 - keep-alive junk
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    tim = j["timings"]
                ch = (j.get("choices") or [{}])[0]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                txt = (ch.get("delta") or {}).get("content") or ""
                if txt:
                    stamps.append(time.time())
                    chunks.append(txt)
    except requests.Timeout as exc:
        return {"tag": tag, "max_tokens": max_tokens, "timeout": True,
                "error": "request timeout: %r" % (exc,), "e2e_s": rnd(time.time() - t0)}
    except Exception as exc:                          # noqa: BLE001 - connection reset mid-stream
        return {"tag": tag, "max_tokens": max_tokens, "error": repr(exc),
                "e2e_s": rnd(time.time() - t0)}
    end = time.time()
    text = "".join(chunks)
    usage = usage or {}
    tim = tim or {}
    ttft = (stamps[0] - t0) if stamps else (end - t0)
    gen = (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    out_tok = int(usage.get("completion_tokens") or tim.get("predicted_n") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or tim.get("prompt_n") or 0)
    prefill_s = float(tim["prompt_ms"]) / 1000.0 if tim.get("prompt_ms") else ttft
    decode_s = float(tim["predicted_ms"]) / 1000.0 if tim.get("predicted_ms") else gen
    queue_s, queue_method = None, ""
    if tim.get("ttft_s") is not None and tim.get("prompt_ms"):
        queue_s = max(0.0, float(tim["ttft_s"]) - float(tim["prompt_ms"]) / 1000.0)
        queue_method = "server"
    itl_ms = None
    if tim.get("predicted_per_token_ms"):
        itl_ms = float(tim["predicted_per_token_ms"])
    elif out_tok > 1 and gen > 0:
        itl_ms = gen * 1000.0 / (out_tok - 1)
    chunk_gap = None
    if len(stamps) > 2:
        gaps = sorted(stamps[i] - stamps[i - 1] for i in range(1, len(stamps)))
        chunk_gap = gaps[len(gaps) // 2] * 1000.0
    cache_n = tim.get("cache_n")
    if cache_n is None:
        cache_n = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "tag": tag, "max_tokens": max_tokens,
        "ttft_s": rnd(ttft), "ttft_server_s": rnd(tim.get("ttft_s")),
        "queue_s": rnd(queue_s), "queue_method": queue_method,
        "gen_s": rnd(gen), "prefill_s": rnd(prefill_s), "decode_s": rnd(decode_s),
        "e2e_s": rnd(end - t0), "out_tokens": out_tok, "prompt_tokens": prompt_tok,
        "cache_n": int(cache_n or 0),
        "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
        "tok_s": rnd((out_tok - 1) / gen, 1) if out_tok > 1 and gen > 0 else None,
        "itl_ms": rnd(itl_ms, 2), "chunk_gap_ms": rnd(chunk_gap, 2), "chunks": len(stamps),
        "finish": finish, "text": text, "sample": snippet(text, 160),
        "error": "", "status": 200,
    }


# ---------------------------------------------------------------- one task in one slot

def run_task(cfg, task, slot, ctx):
    """Turns in order, a check per turn, retries on a failed check, a tool gap between turns."""
    t_start = time.time()
    messages = [{"role": "system", "content": SYS}]
    rec = {"task_id": task["task_id"], "type": task["type"], "slot": slot,
           "started": time.strftime("%H:%M:%S"), "wall_s": None, "ok": False,
           "ttcs_s": None, "retries": 0, "req_timeouts": 0, "timeouts": 0,
           "turns": [], "error": "", "out_tokens": 0, "prompt_tokens": 0,
           "accepted_out_tokens": 0, "tool_wait_s": 0.0}
    ttcs = None
    for ti, t in enumerate(task["turns"]):
        messages.append({"role": "user", "content": t["prompt"]})
        attempt = 0
        while True:
            if time.time() - t_start > cfg["task_timeout"]:
                rec["timeouts"] = 1
                rec["error"] = "task deadline %.0f s exceeded at turn %s" % (cfg["task_timeout"], t["id"])
                break
            r = stream_chat(cfg, messages, t["max_tokens"], "%s/%s" % (task["type"], t["id"]))
            rec["out_tokens"] += r.get("out_tokens") or 0
            rec["prompt_tokens"] += r.get("prompt_tokens") or 0
            if r.get("timeout"):
                rec["req_timeouts"] += 1
            if r.get("error"):
                ok, why = False, r["error"]
            else:
                ok, why = t["check"](r.get("text", ""))
                if not ok and r.get("finish") == "length":
                    why += " (the reply was cut by max_tokens=%d)" % r["max_tokens"]
            with ctx["lock"]:
                ctx["reqs"].append({
                    "slot": slot, "task": task["task_id"], "turn": t["id"], "turn_i": ti,
                    "attempt": attempt, "ok": ok, "why": "" if ok else why,
                    "ttft_s": r.get("ttft_s"), "ttft_server_s": r.get("ttft_server_s"),
                    "queue_s": r.get("queue_s"), "queue_method": r.get("queue_method"),
                    "gen_s": r.get("gen_s"), "prefill_s": r.get("prefill_s"),
                    "decode_s": r.get("decode_s"), "e2e_s": r.get("e2e_s"),
                    "out_tokens": r.get("out_tokens") or 0, "prompt_tokens": r.get("prompt_tokens") or 0,
                    "cache_n": r.get("cache_n") or 0, "itl_ms": r.get("itl_ms"),
                    "reasoning_tokens": r.get("reasoning_tokens") or 0,
                    "finish": r.get("finish"), "error": r.get("error", ""),
                    "status": r.get("status"), "timeout": bool(r.get("timeout")),
                    "tok_s": r.get("tok_s"),
                })
            tr = {"turn": t["id"], "attempt": attempt, "ok": ok,
                  "ttft_s": r.get("ttft_s"), "e2e_s": r.get("e2e_s"),
                  "queue_s": r.get("queue_s"), "itl_ms": r.get("itl_ms"),
                  "out_tokens": r.get("out_tokens") or 0,
                  "prompt_tokens": r.get("prompt_tokens") or 0,
                  "cache_n": r.get("cache_n") or 0, "finish": r.get("finish"),
                  "error": r.get("error", ""), "why": "" if ok else why,
                  "sample": r.get("sample", "")}
            if cfg.get("keep"):
                tr["reply"] = r.get("text", "")
            rec["turns"].append(tr)
            if ok:
                rec["accepted_out_tokens"] += r.get("out_tokens") or 0
                messages.append({"role": "assistant", "content": r.get("text", "")})
                break
            if r.get("text"):
                messages.append({"role": "assistant", "content": r["text"]})
            messages.append({"role": "user", "content":
                             "Your previous reply did not pass the check: %s. Reply again with "
                             "exactly the requested form and nothing else." % (why or "unknown")})
            rec["retries"] += 1
            attempt += 1
            if attempt > cfg["retries"]:
                rec["error"] = "turn %s failed: %s" % (t["id"], why)
                break
        if rec["error"]:
            break
        if ti < len(task["turns"]) - 1 and cfg["tool_wait"] > 0:
            time.sleep(cfg["tool_wait"])
            rec["tool_wait_s"] += cfg["tool_wait"]
        ttcs = time.time() - t_start
    rec["wall_s"] = rnd(time.time() - t_start)
    if not rec["error"] and not rec["timeouts"]:
        rec["ok"] = True
        rec["ttcs_s"] = rnd(ttcs if ttcs is not None else rec["wall_s"])
    with ctx["lock"]:
        ctx["tasks"].append(rec)
    return rec


def slot_worker(cfg, slot, tasks, ctx):
    """One slot: run its own (deterministically shuffled) task list in order."""
    out = []
    for task in tasks:
        deadline = ctx.get("deadline")
        if deadline and time.time() > deadline:
            break
        out.append(run_task(cfg, task, slot, ctx))
    return out


# ---------------------------------------------------------------- metrics

def aggregate(cfg, corpus, tasks, reqs, wall, baseline):
    solved = [t for t in tasks if t["ok"]]
    timeouts = [t for t in tasks if t.get("timeouts")]
    failed = [t for t in tasks if not t["ok"] and not t.get("timeouts")]
    all_reqs = [r for r in reqs if not r.get("error") and r.get("ttft_s") is not None]
    long_reqs = [r for r in all_reqs if r.get("turn_i") == 0]
    ttcs = [t["ttcs_s"] for t in solved]
    ttcs_first = [t["ttcs_s"] for t in solved if not t["retries"]]
    baseline_ttft = baseline.get("ttft_p50_s")
    starve_thr = max(cfg["starve_ttft"], 3.0 * baseline_ttft if baseline_ttft else cfg["starve_ttft"])
    queue_server = [r["queue_s"] for r in all_reqs if r.get("queue_method") == "server"]
    queue_client = []
    if not queue_server and baseline_ttft:
        queue_client = [max(0.0, (r["ttft_s"] or 0) - baseline_ttft) for r in all_reqs]
    queue = queue_server or queue_client
    accepted_reqs = [r for r in reqs if r.get("ok")]
    busy_all = sum(r.get("e2e_s") or 0 for r in all_reqs)
    busy_acc = sum(r.get("e2e_s") or 0 for r in accepted_reqs)
    out_all = sum(r.get("out_tokens") or 0 for r in all_reqs)
    out_acc = sum(r.get("out_tokens") or 0 for r in accepted_reqs)
    prefill_s = sum(r.get("prefill_s") or 0 for r in all_reqs)
    decode_s = sum(r.get("decode_s") or 0 for r in all_reqs)
    prompt_tok = sum(r.get("prompt_tokens") or 0 for r in all_reqs)
    slots_solved = [0] * cfg["slots"]
    slots_starve = [0] * cfg["slots"]
    slots_reqs = [0] * cfg["slots"]
    max_slot_ttft = [0.0] * cfg["slots"]
    for t in solved:
        slots_solved[t["slot"]] += 1
    for r in all_reqs:
        s = r["slot"]
        slots_reqs[s] += 1
        max_slot_ttft[s] = max(max_slot_ttft[s], r.get("ttft_s") or 0.0)
        if (r.get("ttft_s") or 0.0) > starve_thr:
            slots_starve[s] += 1
    n_tasks = len(tasks)
    goodput = (len(solved) / wall * 3600.0) if wall > 0 else None
    per_type = {}
    for ttype in sorted({t["type"] for t in tasks}):
        tt = [t for t in tasks if t["type"] == ttype]
        ss = [t for t in tt if t["ok"]]
        ids = {x["task_id"] for x in tt}
        rr = [r for r in reqs if r["task"] in ids]
        per_type[ttype] = {
            "tasks": len(tt), "solved": len(ss),
            "retries": sum(t["retries"] for t in tt),
            "timeouts": sum(1 for t in tt if t.get("timeouts")),
            "wall_s": rnd(sum(t["wall_s"] or 0 for t in tt)),
            "ttcs_p50_s": pct([t["ttcs_s"] for t in ss], 0.5),
            "ttcs_p95_s": pct([t["ttcs_s"] for t in ss], 0.95),
            "out_tokens": sum(r.get("out_tokens") or 0 for r in rr),
            "tokens": sum((r.get("out_tokens") or 0) + (r.get("prompt_tokens") or 0) for r in rr),
            "agg_tok_s": rnd(sum(r.get("out_tokens") or 0 for r in rr) /
                             max(1e-9, sum(t["wall_s"] or 0 for t in tt)), 1),
            "ttft_p50_s": pct([r.get("ttft_s") for r in rr if r.get("ttft_s") is not None], 0.5),
            "per_stream_tok_s": pct([r.get("tok_s") for r in rr if r.get("tok_s")], 0.5),
        }
    return {
        "tasks": n_tasks, "solved": len(solved), "failed": len(failed), "timeouts": len(timeouts),
        "success_rate": rnd(len(solved) / n_tasks, 4) if n_tasks else None,
        "wall_s": rnd(wall), "slots": cfg["slots"],
        "goodput_tph": rnd(goodput, 2),
        "goodput_ci95_rel": rnd(1.96 / math.sqrt(len(solved)), 4) if solved else None,
        "retries": sum(t["retries"] for t in tasks),
        "retried_tasks": sum(1 for t in tasks if t["retries"]),
        "req_timeouts": sum(t["req_timeouts"] for t in tasks),
        "ttcs_p50_s": pct(ttcs, 0.5), "ttcs_p95_s": pct(ttcs, 0.95), "ttcs_n": len(ttcs),
        "ttcs_first_try_p50_s": pct(ttcs_first, 0.5), "ttcs_first_try_n": len(ttcs_first),
        "ttft_p50_s": pct([r.get("ttft_s") for r in all_reqs], 0.5),
        "ttft_p95_s": pct([r.get("ttft_s") for r in all_reqs], 0.95),
        "ttft_long_p50_s": pct([r.get("ttft_s") for r in long_reqs], 0.5),
        "ttft_long_p95_s": pct([r.get("ttft_s") for r in long_reqs], 0.95),
        "itl_p50_ms": pct([r.get("itl_ms") for r in all_reqs], 0.5),
        "itl_p95_ms": pct([r.get("itl_ms") for r in all_reqs], 0.95),
        "queue_p50_s": pct(queue, 0.5), "queue_p95_s": pct(queue, 0.95),
        "queue_method": "server" if queue_server else ("client-baseline" if queue_client else "none"),
        "queue_n": len(queue),
        "tokens_per_task": rnd((out_all + prompt_tok) / len(solved), 1) if solved else None,
        "prompt_tokens_total": prompt_tok, "out_tokens_total": out_all,
        "committed_out_tokens": out_acc,
        "committed_tok_s_busy": rnd(out_acc / busy_acc, 2) if busy_acc > 0 else None,
        "raw_tok_s_busy": rnd(out_all / busy_all, 2) if busy_all > 0 else None,
        "wall_tok_s": rnd(out_all / wall, 2) if wall > 0 else None,
        "decode_tok_s": rnd(out_all / decode_s, 2) if decode_s > 0 else None,
        "prefill_tok_s": rnd(prompt_tok / prefill_s, 1) if prefill_s > 0 else None,
        "prefill_share": rnd(prefill_s / max(1e-9, busy_all), 4),
        "requests": len(reqs), "req_errors": sum(1 for r in reqs if r.get("error")),
        "requests_ok": len(all_reqs),
        "stalls": sum(1 for r in all_reqs if (r.get("e2e_s") or 0) > cfg["stall_s"]),
        "starvation_total": sum(slots_starve), "starvation_per_slot": slots_starve,
        "starve_threshold_s": rnd(starve_thr), "baseline_ttft_p50_s": baseline_ttft,
        "slots_solved": slots_solved, "slots_requests": slots_reqs,
        "slot_spread": (max(slots_solved) - min(slots_solved)) if slots_solved else None,
        "slot_stalled": sum(1 for x in slots_solved if x == 0),
        "max_slot_ttft_s": [rnd(x) for x in max_slot_ttft],
        "cache_hit_share": rnd(sum(r.get("cache_n") or 0 for r in all_reqs) /
                               max(1, sum(r.get("prompt_tokens") or 0 for r in all_reqs)), 4),
        "per_type": per_type,
        "corpus_est_tokens": corpus["est_tokens"], "corpus_sha256": corpus["sha256"],
    }



# ---------------------------------------------------------------- markdown report

def fmt(v, n=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%." + str(n) + "f") % v
    return str(v)


def md_report(rec):
    m, c, w = rec["metrics"], rec["corpus"], rec["warmup"]
    sk = rec["skeleton"]
    lines = []
    add = lines.append
    add("# Agent-load goodput: %s" % rec["name"])
    add("")
    add("Harness attached to `%s` and never started, stopped or restarted anything: the server "
        "lifecycle stays outside the harness." % rec["url"])
    add("")
    add("## What ran")
    add("")
    add("| field | value |")
    add("|---|---|")
    add("| url | %s |" % rec["url"])
    add("| model | %s |" % rec["model"])
    add("| slots | %d |" % sk["slots"])
    add("| tasks | %d |" % sk["tasks"])
    add("| task mix | %s |" % ", ".join(sk["mix"]))
    add("| tool wait between turns | %s s |" % fmt(sk["tool_wait"]))
    add("| temperature | %s |" % sk["temperature"])
    add("| max_tokens cap | %d |" % sk["max_tokens"])
    add("| thinking | %s |" % sk["thinking"])
    add("| retries per turn | %d |" % sk["retries"])
    add("| task timeout | %s s |" % sk["task_timeout"])
    add("| seed | %d |" % sk["seed"])
    add("| image (recorded) | %s |" % rec["image"])
    add("| env (recorded) | %s |" % (", ".join(rec["env"]) or "-"))
    add("| args (recorded) | %s |" % rec["args"])
    add("| corpus sha256 | %s |" % c["sha256"])
    add("| corpus files | %d (%s .. %s) |" % (len(c["files"]), c["first_file"], c["last_file"]))
    add("| corpus size | %d bytes, ~%d tokens |" % (c["chars"], c["est_tokens"]))
    add("| code block sha256 | %s |" % c["block"]["sha256"])
    add("")
    add("## Goodput")
    add("")
    add("| metric | value |")
    add("|---|---|")
    add("| **solved tasks per hour** | **%s** |" % fmt(m["goodput_tph"]))
    add("| solved / tasks | %d / %d |" % (m["solved"], m["tasks"]))
    add("| success rate | %s |" % fmt(m["success_rate"], 3))
    add("| failed / timed out | %d / %d |" % (m["failed"], m["timeouts"]))
    add("| retries (turns) / retried tasks | %d / %d |" % (m["retries"], m["retried_tasks"]))
    add("| request timeouts | %d |" % m["req_timeouts"])
    add("| measured wall | %s s |" % fmt(m["wall_s"], 1))
    add("| goodput 95%% CI (relative, Poisson) | ±%s %% |" % fmt((m["goodput_ci95_rel"] or 0) * 100, 0))
    add("")
    add("### Per task type")
    add("")
    add("| type | tasks | solved | retries | timeouts | TTCS p50, s | TTCS p95, s | tokens | agg tok/s |")
    add("|---|---|---|---|---|---|---|---|---|")
    for ttype, g in sorted(m["per_type"].items()):
        add("| %s | %d | %d | %d | %d | %s | %s | %d | %s |" % (
            ttype, g["tasks"], g["solved"], g["retries"], g["timeouts"],
            fmt(g["ttcs_p50_s"]), fmt(g["ttcs_p95_s"]), g["tokens"], fmt(g["agg_tok_s"], 1)))
    add("")
    add("## Latency and throughput")
    add("")
    add("| metric | value |")
    add("|---|---|")
    add("| TTCS p50, s (n=%d) | %s |" % (m["ttcs_n"], fmt(m["ttcs_p50_s"])))
    add("| TTCS p95, s | %s |" % fmt(m["ttcs_p95_s"]))
    add("| TTCS p50, s, first try only (n=%d) | %s |" % (m["ttcs_first_try_n"], fmt(m["ttcs_first_try_p50_s"])))
    add("| TTFT p50 / p95, s | %s / %s |" % (fmt(m["ttft_p50_s"]), fmt(m["ttft_p95_s"])))
    add("| TTFT p50 / p95, long-prompt turns, s | %s / %s |" % (
        fmt(m["ttft_long_p50_s"]), fmt(m["ttft_long_p95_s"])))
    add("| ITL p50 / p95, ms | %s / %s |" % (fmt(m["itl_p50_ms"], 1), fmt(m["itl_p95_ms"], 1)))
    add("| queue delay p50 / p95, s (%s) | %s / %s |" % (
        m["queue_method"], fmt(m["queue_p50_s"]), fmt(m["queue_p95_s"])))
    add("| committed tok/s (busy) | %s |" % fmt(m["committed_tok_s_busy"]))
    add("| raw tok/s (busy) | %s |" % fmt(m["raw_tok_s_busy"]))
    add("| decode tok/s | %s |" % fmt(m["decode_tok_s"]))
    add("| prefill tok/s | %s |" % fmt(m["prefill_tok_s"], 0))
    add("| prefill share of request time | %s |" % fmt(m["prefill_share"], 3))
    add("| tokens per solved task | %s |" % fmt(m["tokens_per_task"], 0))
    add("| prompt tokens served from cache | %s %% |" % fmt((m["cache_hit_share"] or 0) * 100, 0))
    add("")
    add("## Starvation and fairness")
    add("")
    add("| slot | requests | solved | slow requests (ttft > %s s) | max ttft, s |" % fmt(m["starve_threshold_s"]))
    add("|---|---|---|---|---|")
    for i in range(len(m["slots_solved"])):
        add("| %d | %d | %d | %d | %s |" % (i, m["slots_requests"][i], m["slots_solved"][i],
                                             m["starvation_per_slot"][i], fmt(m["max_slot_ttft_s"][i])))
    add("")
    add("starvation events in total: **%d**; slots that solved nothing: **%d**; solved-per-slot "
        "spread: **%s**; requests longer than %s s: **%d**" % (
            m["starvation_total"], m["slot_stalled"], fmt(m["slot_spread"]), fmt(sk["stall_s"]), m["stalls"]))
    add("")
    add("## Warm-up (unmeasured)")
    add("")
    add("| metric | value |")
    add("|---|---|")
    add("| warm-up tasks / solved | %d / %d |" % (w.get("tasks", 0), w.get("solved", 0)))
    add("| warm-up wall, s | %s |" % fmt(w.get("wall_s"), 1))
    add("| baseline TTFT p50 (long turns), s | %s |" % fmt(w.get("ttft_p50_s")))
    add("")
    add("## Sample size warnings")
    add("")
    notes = list(rec.get("notes") or [])
    if m["solved"] < 30:
        notes.append("solved < 30: the p50 TTCS and tasks/hour are noisy; see the doc for minimum sizes")
    if m["solved"] < 100:
        notes.append("solved < 100: p95 TTCS and p95 TTFT are not stable yet")
    if m["queue_method"] == "client-baseline":
        notes.append("queue delay is the client-side proxy (server timings absent): ttft - baseline ttft")
    if m["requests"] and m["req_errors"]:
        notes.append("%d requests failed at the HTTP/transport level" % m["req_errors"])
    add("\n".join("- " + n for n in notes) if notes else "- none")
    add("")
    add("## Failure reasons")
    add("")
    fails = {}
    for t in rec["tasks"]:
        if t["ok"]:
            continue
        for tr in t["turns"]:
            if not tr["ok"]:
                key = "%s / %s: %s" % (t["type"], tr["turn"], snippet(tr["why"], 100))
                fails[key] = fails.get(key, 0) + 1
                break
    if fails:
        add("| reason | tasks |")
        add("|---|---|")
        for key, n in sorted(fails.items(), key=lambda kv: -kv[1])[:12]:
            add("| %s | %d |" % (key, n))
    else:
        add("- none: every task passed every check")
    add("")
    return "\n".join(lines) + "\n"



# ---------------------------------------------------------------- --compare

COMPARE_ROWS = [
    ("solved tasks/hour", "goodput_tph", "up", 2),
    ("solved", "solved", "up", 0),
    ("success rate", "success_rate", "up", 3),
    ("retries", "retries", "down", 0),
    ("timeouts", "timeouts", "down", 0),
    ("TTCS p50, s", "ttcs_p50_s", "down", 2),
    ("TTCS p95, s", "ttcs_p95_s", "down", 2),
    ("TTFT p50, s", "ttft_p50_s", "down", 3),
    ("TTFT p95, s", "ttft_p95_s", "down", 3),
    ("TTFT long p50, s", "ttft_long_p50_s", "down", 3),
    ("ITL p50, ms", "itl_p50_ms", "down", 1),
    ("ITL p95, ms", "itl_p95_ms", "down", 1),
    ("queue p50, s", "queue_p50_s", "down", 3),
    ("queue p95, s", "queue_p95_s", "down", 3),
    ("tokens/task", "tokens_per_task", "down", 0),
    ("committed tok/s (busy)", "committed_tok_s_busy", "up", 1),
    ("decode tok/s", "decode_tok_s", "up", 1),
    ("prefill tok/s", "prefill_tok_s", "up", 0),
    ("prefill share", "prefill_share", "down", 3),
    ("starvation events", "starvation_total", "down", 0),
    ("slot spread (solved)", "slot_spread", "down", 0),
    ("requests", "requests", "up", 0),
]

HARD_KEYS = ("different slots", "different tasks", "different task mix", "different corpus",
             "different image", "different args", "different env")


def load_result(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def compare_warnings(a, b):
    warns = []
    ska, skb = a.get("skeleton") or {}, b.get("skeleton") or {}
    for key in ("slots", "tasks", "max_tokens", "retries", "seed", "long_tokens", "temperature",
                "thinking", "tool_wait"):
        if ska.get(key) != skb.get(key):
            warns.append("different %s: %r vs %r" % (key, ska.get(key), skb.get(key)))
    if sorted(ska.get("mix") or []) != sorted(skb.get("mix") or []):
        warns.append("different task mix: %s vs %s" % (ska.get("mix"), skb.get("mix")))
    ca, cb = a.get("corpus") or {}, b.get("corpus") or {}
    if ca.get("sha256") != cb.get("sha256"):
        warns.append("different corpus sha256: the tasks were not the same")
    for key in ("image", "args"):
        if a.get(key) != b.get(key):
            warns.append("different %s: %r vs %r" % (key, a.get(key), b.get(key)))
    if a.get("env") != b.get("env"):
        warns.append("different env (recorded): %r vs %r" % (a.get("env"), b.get("env")))
    return warns


def do_compare(path_a, path_b, label_a, label_b, fail_on_regress=0.0, force=False):
    """Markdown diff of two result files; returns the process exit code."""
    a, b = load_result(path_a), load_result(path_b)
    ma, mb = a.get("metrics") or {}, b.get("metrics") or {}
    warns = compare_warnings(a, b)
    hard = [w for w in warns if w.startswith(HARD_KEYS)]
    na, nb = ma.get("solved") or 0, mb.get("solved") or 0
    noise = 1.96 * math.sqrt((1.0 / na if na else 1.0) + (1.0 / nb if nb else 1.0))
    thr_rate = min(noise, 0.20)          # a cap: a 2-task arm must not excuse a 90% drop
    small = na < 30 or nb < 30
    print("## A/B: %s vs %s" % (label_a, label_b))
    print()
    print("files: %s, %s" % (path_a, path_b))
    print()
    print("| metric | %s | %s | delta | verdict |" % (label_a, label_b))
    print("|---|---|---|---|---|")
    for label, key, direction, nd in COMPARE_ROWS:
        va, vb = ma.get(key), mb.get(key)
        if va is None or vb is None:
            print("| %s | %s | %s | - | ? |" % (label, fmt(va, nd), fmt(vb, nd)))
            continue
        if va == vb:
            rel, verdict = 0.0, "same"
        elif not va or not vb:
            rel, verdict = None, "?"
        else:
            rel = (vb - va) / abs(va)
            thr = thr_rate if key in ("goodput_tph", "solved", "success_rate") else 0.02
            if abs(rel) <= thr:
                verdict = "noise"
            elif (rel > 0) == (direction == "up"):
                verdict = "better"
            else:
                verdict = "worse"
        print("| %s | %s | %s | %s | %s |" % (
            label, fmt(va, nd), fmt(vb, nd),
            ("%+.1f%%" % (rel * 100)) if rel is not None else "-", verdict))
    print()
    print("### Per task type: solved / tasks")
    print()
    ta, tb = ma.get("per_type") or {}, mb.get("per_type") or {}
    print("| type | %s | %s |" % (label_a, label_b))
    print("|---|---|---|")
    for ttype in sorted(set(ta) | set(tb)):
        ga, gb = ta.get(ttype) or {}, tb.get(ttype) or {}
        print("| %s | %d / %d | %d / %d |" % (ttype, ga.get("solved", 0), ga.get("tasks", 0),
                                              gb.get("solved", 0), gb.get("tasks", 0)))
    print()
    print("### Comparability")
    print()
    if warns:
        for w in warns:
            print("- " + w)
    else:
        print("- same slots, same task mix, same corpus, same recorded image/env/args")
    print()
    print("### Verdict")
    print()
    ga, gb = ma.get("goodput_tph"), mb.get("goodput_tph")
    if ga and gb is not None:
        rel = (gb - ga) / ga
        if abs(rel) <= thr_rate:
            print("- goodput: within the sampling noise (+-%d%% at this sample size)" % round(thr_rate * 100))
        else:
            print("- goodput: %s by %.1f%% (%s -> %s solved tasks/hour)" % (
                "up" if rel > 0 else "down", abs(rel) * 100, fmt(ga), fmt(gb)))
    else:
        print("- goodput: no solved task in one arm, the ratio is undefined")
    if small:
        print("- SAMPLE: solved %d vs %d, under the 30-task floor: the rate and its ratio are "
              "indicative only, not a verdict (see docs/BENCH-AGENTLOAD.md)" % (na, nb))
    rc = 0
    if hard and not force:
        print("- NOT COMPARABLE: fix the differences above or pass --force")
        rc = 2
    if fail_on_regress:
        if ga and gb is not None and gb < ga * (1.0 - fail_on_regress / 100.0) and abs(gb - ga) / ga > thr_rate:
            print("- REGRESSION: goodput fell more than %.1f%%" % fail_on_regress)
            rc = 1
    return rc


# ---------------------------------------------------------------- --self-test (no server)

def corrupt_reply(turn_id, expect, corpus):
    """A wrong reply for a turn: the self-test proves each check rejects it."""
    tokens = [n["token"] for n in corpus["needles"]]
    files = [n["file"] for n in corpus["needles"]]
    if turn_id == "t1_search":
        return json.dumps({"tool": "search_files",
                           "args": {"query": tokens[0],
                                    "path": os.path.join(os.path.dirname(files[0]), "not-the-file.md")},
                           "why": "guessed the file"})
    if turn_id == "t2_patch":
        return json.dumps({"old": "step_1_5", "new": "clean_rows_v2", "why": "renamed to the wrong name"})
    if turn_id == "t3_grep":
        return json.dumps({"tool": "grep",
                           "args": {"pattern": tokens[1] + "X", "path": files[1]}, "why": "token typo"})
    if turn_id == "t3_untruncate":
        return json.dumps({"old": "limit", "new": "", "why": "not the two lines"})
    if turn_id == "t3_copy":
        lines = expect.split("\n")
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].strip():
                lines[i] = lines[i] + " # changed"
                break
        return "\n".join(lines)
    if turn_id == "t3_json":
        obj = json.loads(expect)
        obj["files"] = obj["files"] + 1
        return json.dumps(obj)
    if turn_id == "t3_edit_json":
        return json.dumps({"tool": "edit_file",
                           "args": {"path": "pkg/norm.py", "old": BUGGY_LINE,
                                    "new": "    return items[:k + 0]"}, "why": "wrong replacement"})
    if turn_id == "t4_final":
        return "FINAL: %s %s %s" % (tokens[0], tokens[1], "ZZZZZZZZ")
    if turn_id == "t4_func":
        return BUGGY
    return None


def self_test(cfg):
    """No server, no network, no GPU: prove the corpus, every check and the aggregator work."""
    corpora = build_corpus(cfg["docs"], cfg["long_tokens"])
    scratch = os.path.join(cfg["corpus"], "self-test")
    os.makedirs(scratch, exist_ok=True)
    results = []

    def want(name, ok, why=""):
        results.append((name, bool(ok), why))

    want("corpus: est tokens within 20% of --long-tokens",
         0.8 <= corpora["est_tokens"] / float(cfg["long_tokens"]) <= 1.3,
         "%d vs %d" % (corpora["est_tokens"], cfg["long_tokens"]))
    want("corpus: exactly 3 needles", len(corpora["needles"]) == 3, str(len(corpora["needles"])))
    want("corpus: 12..40 lines in the copy block", 12 <= corpora["block"]["lines"] <= 40,
         str(corpora["block"]["lines"]))
    want("corpus: block sha256 hex", len(corpora["block"]["sha256"]) == 64)
    for ttype in cfg["mix"]:
        task = build_task(ttype, 0, corpora, cfg, scratch)
        want("task %s: 4 turns" % ttype, len(task["turns"]) == 4, str(len(task["turns"])))
        for t in task["turns"]:
            ok, why = t["check"](t["expect"])
            want("check %s/%s accepts the ideal reply" % (ttype, t["id"]), ok, why)
            bad = corrupt_reply(t["id"], t["expect"], corpora)
            if bad is None:
                continue
            ok, why = t["check"](bad)
            want("check %s/%s rejects a wrong reply" % (ttype, t["id"]), not ok, why)
    obj, _ = extract_json('sure, here it is: {"a": {"b": [1, 2]}, "c": "x} y"} done')
    want("extract_json: finds a nested object inside prose", obj == {"a": {"b": [1, 2]}, "c": "x} y"}, repr(obj))
    obj, _ = extract_json("no markup here")
    want("extract_json: None without an object", obj is None)
    block = "line one\n  line two\n\nline three"
    want("norm_block: tolerates a wrapping fence and trailing blanks",
         norm_block(FENCE + "python\n" + block + "\n" + FENCE) == block, "")
    want("pct: median of 1..4", pct([1, 2, 3, 4], 0.5) == 2.5, str(pct([1, 2, 3, 4], 0.5)))
    fake_cfg = {"slots": 2, "starve_ttft": 5.0, "stall_s": 60.0, "mix": cfg["mix"]}
    fake_tasks = [
        {"task_id": 0, "type": "retrieval", "slot": 0, "ok": True, "ttcs_s": 10.0, "retries": 0,
         "timeouts": 0, "req_timeouts": 0, "wall_s": 11.0},
        {"task_id": 1, "type": "retrieval", "slot": 1, "ok": False, "ttcs_s": None, "retries": 1,
         "timeouts": 0, "req_timeouts": 0, "wall_s": 12.0},
        {"task_id": 2, "type": "copy", "slot": 0, "ok": True, "ttcs_s": 20.0, "retries": 0,
         "timeouts": 0, "req_timeouts": 0, "wall_s": 20.0},
    ]
    fake_reqs = [
        {"slot": 0, "task": 0, "turn": "t1_search", "turn_i": 0, "ok": True, "ttft_s": 1.0,
         "e2e_s": 3.0, "prefill_s": 0.8, "decode_s": 2.0, "out_tokens": 40, "prompt_tokens": 8000,
         "cache_n": 0, "itl_ms": 30.0, "queue_s": None, "queue_method": "", "error": "", "tok_s": 20.0},
        {"slot": 1, "task": 1, "turn": "t1_search", "turn_i": 0, "ok": False, "ttft_s": 6.0,
         "e2e_s": 4.0, "prefill_s": 1.0, "decode_s": 2.5, "out_tokens": 30, "prompt_tokens": 8000,
         "cache_n": 0, "itl_ms": 40.0, "queue_s": None, "queue_method": "", "error": "", "tok_s": 12.0},
        {"slot": 0, "task": 2, "turn": "t3_copy", "turn_i": 2, "ok": True, "ttft_s": 1.2,
         "e2e_s": 5.0, "prefill_s": 0.9, "decode_s": 4.0, "out_tokens": 300, "prompt_tokens": 9000,
         "cache_n": 8000, "itl_ms": 12.0, "queue_s": None, "queue_method": "", "error": "", "tok_s": 75.0},
    ]
    agg = aggregate(fake_cfg, {"est_tokens": 8000, "sha256": "0" * 64}, fake_tasks, fake_reqs, 30.0,
                    {"ttft_p50_s": 1.0})
    want("aggregate: goodput is solved per hour", agg["goodput_tph"] == 240.0, str(agg["goodput_tph"]))
    want("aggregate: one slow request is a starvation event", agg["starvation_total"] == 1,
         str(agg["starvation_total"]))
    want("aggregate: queue falls back to the client baseline", agg["queue_method"] == "client-baseline",
         agg["queue_method"])
    want("aggregate: per_type covers the mix it saw",
         set(agg["per_type"]) == {"retrieval", "copy"}, str(sorted(agg["per_type"])))
    src = ""
    try:
        with open(os.path.abspath(__file__), encoding="utf-8") as fh:
            src = fh.read()
    except OSError:
        pass
    lifecycle = [("docker", " run"), ("docker", " start"), ("docker", " restart"), ("gpu_queue", "_submit")]
    want("no server lifecycle in this file",
         not any((a + b) in src for a, b in lifecycle))
    bad = 0
    for name, ok, why in results:
        print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  <- " + (why or "")))
        if not ok:
            bad += 1
    print()
    print("self-test: %d passed, %d failed, corpus %d files / %d bytes / ~%d tokens / sha %s" % (
        len(results) - bad, bad, len(corpora["files"]), corpora["chars"],
        corpora["est_tokens"], corpora["sha256"][:16]))
    return 1 if bad else 0



# ---------------------------------------------------------------- CLI

def make_parser():
    ap = argparse.ArgumentParser(
        prog="agentload.py",
        description="Goodput harness for a multi-agent coding load: solved tasks per hour at unchanged "
                    "quality. It ATTACHES to an already running server at --url and never starts or "
                    "stops one (no docker, no GPU work). --image/--env/--mount/--args/--gpus are "
                    "recorded into the result only.",
        epilog="docs/BENCH-AGENTLOAD.md has the metric definitions, the task table and the minimum "
               "sample sizes.")
    ap.add_argument("--name", help="result name: <out>/<name>.json and <out>/<name>.md")
    ap.add_argument("--self-test", action="store_true", help="check the harness locally: no server, no GPU")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                    help="diff two result files instead of running a load")
    ap.add_argument("--label-a", default="A", help="name of the first arm in --compare")
    ap.add_argument("--label-b", default="B", help="name of the second arm in --compare")
    ap.add_argument("--fail-on-regress", type=float, default=0.0, metavar="PCT",
                    help="--compare exits 1 when solved tasks/hour fall more than PCT%%")
    ap.add_argument("--force", action="store_true", help="--compare ignores a config mismatch")

    g = ap.add_argument_group("server to attach to (nothing is started here)")
    g.add_argument("--url", default="", help="base URL of the running server (default http://127.0.0.1:<port>)")
    g.add_argument("--port", type=int, default=18070, help="port for the default --url (default 18070)")
    g.add_argument("--model", default="", help="model id (default: the first id from /v1/models)")
    g.add_argument("--wait", type=float, default=30.0, help="seconds to wait for /v1/models (default 30)")

    g = ap.add_argument_group("served config, recorded only (this harness never runs docker)")
    g.add_argument("--image", default="qengine:2.3.0-mig")
    g.add_argument("--env", action="append", default=[], help="NAME=VALUE, repeatable; recorded, never applied")
    g.add_argument("--mount", action="append", default=[], help="host:container[:ro]; recorded, never mounted")
    g.add_argument("--args", default=DEFAULT_ARGS, help="server arguments; recorded, never used")
    g.add_argument("--gpus", default="0,1", help="GPU selection; recorded, never used")

    g = ap.add_argument_group("load")
    g.add_argument("--slots", type=int, default=8, help="concurrent agent slots (default 8)")
    g.add_argument("--tasks", type=int, default=0, help="total tasks (default 3 per slot)")
    g.add_argument("--task-mix", default=",".join(TASK_TYPES), help="comma-separated task types")
    g.add_argument("--tool-wait", type=float, default=1.5, help="seconds of tool latency between turns")
    g.add_argument("--duration", type=float, default=0.0, help="stop starting new tasks after N seconds")
    g.add_argument("--seed", type=int, default=1234, help="seed for the task order (default 1234)")

    g = ap.add_argument_group("model call")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--max-tokens", type=int, default=2000, help="per-turn cap, thinking included")
    g.add_argument("--thinking", choices=("default", "on", "off"), default="default")
    g.add_argument("--timeout", type=float, default=300.0, help="per-request read timeout, s")
    g.add_argument("--task-timeout", type=float, default=900.0, help="per-task deadline, s")
    g.add_argument("--retries", type=int, default=1, help="re-asks after a failed check")

    g = ap.add_argument_group("load shape and accounting")
    g.add_argument("--warm", type=int, default=1, help="warm-up tasks per type, unmeasured (0 = off)")
    g.add_argument("--long-tokens", type=int, default=8000, help="long prompt size, tokens (estimate)")
    g.add_argument("--docs", default=DOCS_DEFAULT, help="markdown the long prompt is built from")
    g.add_argument("--starve-ttft", type=float, default=5.0,
                   help="a request slower than this (or 3x the baseline) is a starvation event")
    g.add_argument("--stall-s", type=float, default=60.0, help="a request longer than this is a stall")
    g.add_argument("--no-exec", action="store_true",
                   help="fixfunc: no sandboxed run, accept the canonical line instead")
    g.add_argument("--corpus", default="/tmp/qe-agentload-corpus",
                   help="harness scratch dir (per-slot edits); NOT the server corpus mount")
    g.add_argument("--out", default=os.path.join(HERE, "results"), help="where the JSON and the .md go")
    g.add_argument("--keep", action="store_true", help="keep the scratch dir and the full replies")
    return ap


def build_cfg(a):
    cfg = {
        "url": (a.url or ("http://127.0.0.1:%d" % a.port)).rstrip("/"),
        "model": a.model,
        "timeout": a.timeout, "task_timeout": a.task_timeout, "retries": a.retries,
        "tool_wait": a.tool_wait, "temperature": a.temperature, "max_tokens": a.max_tokens,
        "thinking": a.thinking, "slots": a.slots, "tasks": a.tasks or (3 * a.slots),
        "mix": [t.strip() for t in a.task_mix.split(",") if t.strip()],
        "seed": a.seed, "long_tokens": a.long_tokens, "docs": a.docs, "corpus": a.corpus,
        "keep": a.keep, "no_exec": a.no_exec, "starve_ttft": a.starve_ttft,
        "stall_s": a.stall_s, "wait": a.wait, "duration": a.duration,
    }
    bad = [t for t in cfg["mix"] if t not in TASK_TYPES]
    if bad:
        raise SystemExit("unknown task type(s) %s; known: %s" % (bad, ", ".join(TASK_TYPES)))
    if cfg["slots"] < 1:
        raise SystemExit("--slots must be at least 1")
    return cfg


def run_load(a, cfg):
    os.makedirs(a.out, exist_ok=True)
    corpus_dir = os.path.join(cfg["corpus"], cfg["name"])
    if os.path.isdir(corpus_dir):
        shutil.rmtree(corpus_dir)
    os.makedirs(corpus_dir)

    models, why = wait_server(cfg)
    if models is None:
        print("ERROR: nothing answers /v1/models at %s (%s)." % (cfg["url"], why))
        print("This harness never starts a server. Bring one up yourself (one image, one port; see "
              "docs/BENCH-AGENTLOAD.md) and point --url/--port at it.")
        return 4
    if not cfg["model"]:
        data = models.get("data") or []
        cfg["model"] = (data[0] or {}).get("id", "") if data else ""
    if not cfg["model"]:
        print("ERROR: /v1/models returned no model id; pass --model explicitly.")
        return 4
    props, _ = fetch_json(cfg["url"], "/props")
    stats0, _ = fetch_json(cfg["url"], "/api/stats")

    notes = []
    max_seqs = None
    if isinstance(props, dict):
        max_seqs = props.get("max_num_seqs") or props.get("total_slots")
        if max_seqs is None:
            max_seqs = (props.get("default_generation_settings") or {}).get("n_seqs")
    if max_seqs and cfg["slots"] > int(max_seqs):
        notes.append("--slots %d is above the server's max_num_seqs %s: requests must wait, so "
                     "starvation and a low goodput are expected and are not a benchmark result"
                     % (cfg["slots"], max_seqs))

    corpus = build_corpus(cfg["docs"], cfg["long_tokens"])
    n_tasks = max(1, cfg["tasks"])
    rng = random.Random(cfg["seed"])
    order = [cfg["mix"][i % len(cfg["mix"])] for i in range(n_tasks)]
    rng.shuffle(order)
    slots = cfg["slots"]
    per_slot = [[] for _ in range(slots)]
    for i, ttype in enumerate(order):
        scratch = os.path.join(corpus_dir, "slot-%02d" % (i % slots))
        per_slot[i % slots].append(build_task(ttype, i, corpus, cfg, scratch))
    for lst in per_slot:
        rng.shuffle(lst)

    warm = {"tasks": 0, "solved": 0, "wall_s": 0.0, "ttft_p50_s": None, "requests": 0}
    if cfg["warm"] > 0:
        wctx = {"reqs": [], "tasks": [], "lock": threading.Lock()}
        t0 = time.time()
        for ttype in cfg["mix"]:
            for k in range(cfg["warm"]):
                task = build_task(ttype, -1 - k, corpus, cfg, os.path.join(corpus_dir, "warm"))
                run_task(cfg, task, 0, wctx)
        warm["wall_s"] = rnd(time.time() - t0)
        warm["tasks"] = len(wctx["tasks"])
        warm["solved"] = sum(1 for t in wctx["tasks"] if t["ok"])
        warm["requests"] = len(wctx["reqs"])
        warm["ttft_p50_s"] = pct([r.get("ttft_s") for r in wctx["reqs"]
                                  if r.get("ttft_s") is not None], 0.5)
        if warm["tasks"] and not warm["solved"]:
            first = [tr for t in wctx["tasks"] for tr in t["turns"] if not tr["ok"]][:3]
            print("ERROR: 0 of %d warm-up tasks passed. Nothing is measured: the checks and this "
                  "model do not agree, which is a harness/quality problem, not a goodput number." %
                  warm["tasks"])
            for tr in first:
                print("  %s -> %s" % (tr["turn"], tr["why"]))
            rec = {"name": a.name, "kind": "agentload", "ready": True, "gate": "warmup_zero",
                   "stamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": cfg["model"],
                   "url": cfg["url"], "image": a.image, "env": a.env, "args": a.args,
                   "gpus": a.gpus, "warmup": warm, "notes": notes,
                   "corpus": {k: v for k, v in corpus.items() if k != "text"}}
            write_json(os.path.join(a.out, a.name + ".json"), rec)
            if not cfg["keep"]:
                shutil.rmtree(corpus_dir, ignore_errors=True)
            return 3
        if warm["solved"] < warm["tasks"]:
            notes.append("warm-up: %d of %d tasks passed; the checks or the model are marginal"
                         % (warm["solved"], warm["tasks"]))

    ctx = {"reqs": [], "tasks": [], "lock": threading.Lock(),
           "deadline": (time.time() + cfg["duration"]) if cfg["duration"] > 0 else None}
    go = threading.Event()

    def worker(slot):
        go.wait()
        return slot_worker(cfg, slot, per_slot[slot], ctx)

    from concurrent.futures import ThreadPoolExecutor
    t_go = time.time()
    with ThreadPoolExecutor(max_workers=slots) as ex:
        futs = [ex.submit(worker, s) for s in range(slots)]
        go.set()
        for f in futs:
            f.result()
    wall = time.time() - t_go

    tasks, reqs = list(ctx["tasks"]), list(ctx["reqs"])
    metrics = aggregate(cfg, corpus, tasks, reqs, wall, warm)
    groups = []
    for ttype in sorted(metrics["per_type"]):
        ids = {t["task_id"] for t in tasks if t["type"] == ttype}
        rr = [r for r in reqs if r["task"] in ids]
        g = metrics["per_type"][ttype]
        groups.append({
            "scenario": ttype, "concurrency": slots,
            "requests": [{"turn": r["turn"], "ttft_s": r["ttft_s"], "gen_s": r["gen_s"],
                          "out_tokens": r["out_tokens"], "prompt_tokens": r["prompt_tokens"],
                          "tok_s": r.get("tok_s"), "e2e_s": r["e2e_s"], "ok": r["ok"]}
                         for r in rr],
            "wall_s": g["wall_s"], "out_tokens": g["out_tokens"],
            "agg_tok_s": g["agg_tok_s"], "per_stream_tok_s": g["per_stream_tok_s"],
            "ttft_p50_s": g["ttft_p50_s"],
        })
    rec = {
        "name": a.name, "kind": "agentload", "ready": True, "why": "",
        "stamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "url": cfg["url"], "model": cfg["model"], "port": a.port,
        "image": a.image, "env": a.env, "mount": a.mount, "args": a.args, "gpus": a.gpus,
        "skeleton": {"slots": slots, "tasks": n_tasks, "mix": cfg["mix"],
                     "tool_wait": cfg["tool_wait"], "temperature": cfg["temperature"],
                     "max_tokens": cfg["max_tokens"], "thinking": cfg["thinking"],
                     "retries": cfg["retries"], "task_timeout": cfg["task_timeout"],
                     "timeout": cfg["timeout"], "seed": cfg["seed"],
                     "long_tokens": cfg["long_tokens"], "no_exec": cfg["no_exec"],
                     "keep": cfg["keep"], "starve_ttft": cfg["starve_ttft"],
                     "stall_s": cfg["stall_s"], "duration": cfg["duration"]},
        "server": {"models": models, "props": props, "stats0": stats0, "stats1": None},
        "corpus": {k: v for k, v in corpus.items() if k != "text"},
        "warmup": warm,
        "tasks": tasks,
        "requests": reqs,
        "groups": groups,
        "metrics": metrics,
        "notes": notes,
    }
    rec["server"]["stats1"], _ = fetch_json(cfg["url"], "/api/stats")
    path_json = os.path.join(a.out, a.name + ".json")
    path_md = os.path.join(a.out, a.name + ".md")
    write_json(path_json, rec)
    report = md_report(rec)
    with open(path_md, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)
    print("wrote %s and %s" % (path_json, path_md))
    if not cfg["keep"]:
        shutil.rmtree(corpus_dir, ignore_errors=True)
    return 0


def main(argv=None):
    ap = make_parser()
    a = ap.parse_args(argv)
    if a.self_test:
        cfg = build_cfg(a)
        return self_test(cfg)
    if a.compare:
        return do_compare(a.compare[0], a.compare[1], a.label_a, a.label_b,
                          a.fail_on_regress, a.force)
    if not a.name:
        ap.error("--name is required for a load run (or use --self-test / --compare)")
    cfg = build_cfg(a)
    cfg["name"] = a.name
    try:
        return run_load(a, cfg)
    except KeyboardInterrupt:
        print("interrupted: the server was not touched (this harness never runs one)")
        return 130


if __name__ == "__main__":
    sys.exit(main())
