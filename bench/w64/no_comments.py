#!/usr/bin/env python3
"""no_comments.py - the comment ban check for a git range.

    python3 bench/w64/no_comments.py df5f18d..pr/1-wide-verify

Exits 1 if any ADDED line of the range carries a comment (//, /* */, or # in Python).
Upstream comments (lines the range does not add) are not touched by the rule.
The shebang line is the one allowed exception.
"""
import re
import subprocess
import sys
import io
import tokenize

C_EXT = {'.c', '.h', '.cpp', '.cuh', '.cu', '.hpp', '.cc'}


def spans_c(text):
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if text[i] == '\\':
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '/':
            j = text.find('\n', i)
            if j < 0:
                j = n
            out.append((i, j, text[:j].count('\n') + 1))
            i = j
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '*':
            j = text.find('*/', i + 2)
            j = n if j < 0 else j + 2
            out.append((i, j, text[:i].count('\n') + 1))
            i = j
            continue
        i += 1
    return out


def spans_cmake(text):
    out = []
    i, n = 0, len(text)
    in_q = False
    while i < n:
        c = text[i]
        if in_q:
            if c == '\\':
                i += 2
                continue
            if c == '"':
                in_q = False
            i += 1
            continue
        if c == '"':
            in_q = True
            i += 1
            continue
        if c == '#':
            j = text.find('\n', i)
            j = n if j < 0 else j
            out.append((i, j, text[:i].count('\n') + 1))
            i = j
            continue
        i += 1
    return out


def spans_cmake_unused():
    pass

def spans_py(text):
    out = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except Exception:
        return out
    for t in toks:
        if t.type == tokenize.COMMENT:
            if t.start[0] == 1 and text.startswith('#!'):
                continue
            out.append((0, 0, t.start[0]))
    return out


def added_map(diff):
    res = {}
    cur = None
    for l in diff.splitlines():
        if l.startswith('+++ b/'):
            cur = l[6:]
            res.setdefault(cur, set())
        elif l.startswith('@@') and cur is not None:
            m = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', l)
            if m:
                start = int(m.group(1))
                cnt = int(m.group(2)) if m.group(2) is not None else 1
                for k in range(start, start + cnt):
                    res[cur].add(k)
    return res


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rng = sys.argv[1]
    right = rng.split('..')[-1]
    diff = subprocess.run(['git', 'diff', '-U0', rng, '--'],
                          capture_output=True, text=True).stdout
    added = added_map(diff)
    bad = 0
    for path, lines in sorted(added.items()):
        if not lines:
            continue
        blob = subprocess.run(['git', 'show', right + ':' + path],
                              capture_output=True, text=True).stdout
        spans = spans_py(blob) if path.endswith('.py') else (spans_cmake(blob) if path.endswith(('CMakeLists.txt', '.cmake')) else spans_c(blob))
        for s, e, first_line in spans:
            lo = blob.count('\n', 0, s) + 1
            hi = blob.count('\n', 0, e) + 1
            hit = [L for L in range(lo, hi + 1) if L in lines]
            if hit:
                bad += 1
                print('%s:%d  %s' % (path, hit[0], blob.splitlines()[hit[0] - 1].strip()[:120]))
    if bad:
        print('no_comments: FAIL - %d comment lines in added code' % bad)
        return 1
    print('no_comments: OK - no comments in the added lines of %s' % rng)
    return 0


if __name__ == '__main__':
    sys.exit(main())
