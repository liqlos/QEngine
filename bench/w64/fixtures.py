"""Deterministic workload fixtures for the Wide-64 A/B. No files, no network, no randomness."""


def code_file(seed=1, blocks=22):
    """A source file that repeats a shape but not its text: editing it copies long spans."""
    out = []
    for i in range(blocks):
        out.append(
            "def step_%d_%d(rows, limit=None):\n" % (seed, i)
            + '    """Normalise batch %d.%d: trim, drop empty, keep the input order."""\n' % (seed, i)
            + "    out = []\n"
            + "    for r in rows:\n"
            + "        if not r:\n"
            + "            continue\n"
            + "        v = r.strip()\n"
            + "        if limit is not None and len(v) > limit:\n"
            + "            v = v[:limit]\n"
            + "        out.append(v.lower())\n"
            + "    return out\n\n\n"
        )
    return "".join(out)


def spec_module():
    """The module the edit tasks operate on (stable text, so A/B arms see the same prompt)."""
    return code_file(1, 22)


EDIT = (
    "Here is a file from our repository.\n\n```python\n%s\n```\n\n"
    "Rewrite the whole file with one change: the helper `step_1_5` is now called `clean_rows`. "
    "Change every call site and the definition, and nothing else. Answer with the file only, no prose, "
    "no code fences."
)

EDIT2 = (
    "Here is the file again, after the last revision.\n\n```python\n%s\n```\n\n"
    "One more change: `step_1_9` is now `coerce_rows`. Keep everything else byte for byte. "
    "Answer with the file only."
)

FRESH = (
    "Write a Python module with an LRU cache that is safe under threads: a fixed capacity, "
    "per-key locks, statistics counters, an iterator over the live keys and a test class. "
    "Type hints and docstrings, no prose."
)

TOOL = (
    "You are a coding agent with tools. Read the request and answer with one JSON object only.\n\n"
    "Request: the test `tests/test_parse.py::test_quoted_fields` fails on main. Find the cause, "
    "fix it, and run the test again.\n\n"
    "Tools: search_files(query, path), read_file(path, offset, limit), edit_file(path, old, new), "
    "run_tests(node_id).\n\n"
    'Answer as {"steps": [{"tool": "...", "args": {...}, "why": "..."}], "final": "..."}'
)



REPEAT = (
    "Reproduce the file below exactly as it is: same lines, same order, same text, no commentary, no code fences.\n\n\n```python\n%s\n```"
    )


def block(seed=7, blocks=18):
    """A block whose text the answer copies: long verbatim matches for the lookup drafter."""
    return code_file(seed, blocks)


def prompt(name):
    if name == "edit":
        return EDIT % spec_module()
    if name == "edit2":
        return EDIT2 % spec_module()
    if name == "fresh":
        return FRESH
    if name == "tool":
        return TOOL
    if name == "repeat":
        return REPEAT % block()
    raise SystemExit("unknown scenario: " + name)


def warm(name):
    """Requests to run (unmeasured) before the measured ones: they fill the corpus ring."""
    if name == "edit2":
        return ["edit"]
    if name == "repeat":
        return []
    return []
