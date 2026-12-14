#!/usr/bin/env python3
"""flags.py - index of every environment switch the engine reads: name, site, default, type,
and whether a document or an arm mentions it.

WHY
  The engine reads its switches through ~1700 call sites and nothing lists them, so "what is
  the default?", "is this switch live?" and "was it ever measured?" are grep work every time.
  docs/FLAGS.md is the curated registry; this script is the index that registry is cut from,
  and the gate that keeps it honest (--undocumented).

WHAT IT PARSES
  The trees named by --roots (default: src) in one os.walk that also visits docs/ and bench/
  for the mention column. Recognised call shapes:
    env_int("NAME", 12)   env_str("NAME", "x")   env_double("NAME", 0.5)
    env_bool("NAME", 0)   env_u64("NAME", 0)     env_float("NAME", 0.f)
    env_ll("NAME", 0)     env_set("NAME")        getenv("NAME")
  The default is the second argument when the call has one. A bare getenv() carries none, so
  the default is recovered from the pattern around it - ternary `getenv("X") ? atoi(..) : 4`,
  `!= nullptr` (0), `== nullptr` (1), `!getenv(..)` (1) - and printed as `?` when only an
  expression decides it. Python is parsed only when a root names it (--roots src,server):
  os.environ.get, os.getenv and the server/qe_env.py wrappers env_int/env_str/env_float/env_bool.

OUTPUT
  NAME | file:line | default | type | docs
  docs = `doc` (docs/, archive excluded) + `arch` (docs/archive only) + `bench` (bench/),
  `-` when no file there mentions the name. Sorted by name, file, line: same tree, same table.

FLAGS
  --md            markdown table instead of the aligned text table
  --filter P      only names starting with P; repeatable, OR
  --undocumented  only rows that no docs/ and no bench/ file mentions
  --json          machine-readable {"counts": {...}, "rows": [...]}
  --dead          heuristic: only rows whose read assigns a variable the file never uses again
  --roots A,B     trees to parse (default src)
  --root PATH     repository root (default: three levels above this script)

LIMITS
  A default that is an expression is printed as written (truncated), never evaluated.
  `--dead` looks at declarations only (`const bool x = getenv(...)`), so it misses a switch
  reached through a name that is also an English word, and it cannot see a switch that is
  read but whose branch is unreachable - that still needs a read of both sites. A flag that
  is dead gets deleted rather than documented (docs/FLAGS.md, section "Правила").

  No environment, no network, no timestamps, no randomness: one walk, one table.
"""

import argparse
import json
import os
import re
import sys

VERSION = 1

SOURCE_EXTS = frozenset((".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".py"))
TU_EXTS = frozenset((".c", ".cc", ".cpp", ".cxx", ".cu"))  # a static in one of these is file-local
SKIP_DIRS = frozenset((".git", "__pycache__", ".venv", "node_modules", ".cache", "img", ".pytest_cache"))
MAX_FILE_BYTES = 8 << 20  # a source or doc file bigger than this is not a source or a doc
MERGE_LINES = 8           # a call whose arguments continue further than this is not a call we read

CALL_RE = re.compile(
    r'\b(env_int|env_bool|env_float|env_str|env_u64|env_double|env_ll|env_set|getenv)'
    r'\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"'
)
PY_CALL_RE = re.compile(
    r'\b(os\.environ\.get|os\.getenv|environ\.get|env_int|env_str|env_float|env_bool|env_double)'
    r'\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"(?:\s*,\s*([^)\n]+))?'
)
TOKEN_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]{2,}')
DECL_RE = re.compile(
    r'\bstatic\s+(?:const\s+)?(?:bool|int|double|float|long long|unsigned|std::string|auto)'
    r'\s+([A-Za-z_]\w*)\s*=\s*[^;\n]*?\b(?:env_[a-z0-9_]+|getenv)\s*\('
)
RE_NULLPTR = re.compile(r'\s*([!=]=)\s*(?:nullptr|NULL)')
RE_TERNARY = re.compile(r'\s*\?\s*.{0,90}?:\s*(-?\d+(?:\.\d+)?[fFuUlL]*|true|false)\b')
RE_BOOLISH = re.compile(r'\s*(?:&&|\|\||[!=]=|[<>])')

C_TYPES = {
    "env_int": "int", "env_bool": "bool", "env_float": "float", "env_str": "str",
    "env_u64": "u64", "env_double": "double", "env_ll": "i64", "env_set": "bool",
}
PY_TYPES = {"env_int": "int", "env_str": "str", "env_float": "double", "env_bool": "bool",
            "env_double": "double"}
BUCKETS = ("doc", "arch", "bench")


def read_text(path):
    """The file decoded as text, or None for a binary, huge or unreadable file."""
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return None
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", "replace")


def skip_literal(line, start):
    """Index just past the string literal that opens at `start` (tolerates an unterminated one)."""
    quote = line[start]
    i = start + 1
    while i < len(line):
        if line[i] == "\\":
            i += 2
            continue
        if line[i] == quote:
            return i + 1
        i += 1
    return len(line)


def call_tail(lines, row, col):
    """Arguments of a call that starts at (row, col), and the position of its closing paren.

    Returns (text, close_row, close_col); close_col is -1 when the paren is not found within
    MERGE_LINES lines, and the caller then treats the default as unknown.
    """
    depth = 0
    r = row
    c = col
    parts = []
    while r < len(lines) and r - row < MERGE_LINES:
        line = lines[r]
        i = c
        while i < len(line):
            ch = line[i]
            if ch == '"' or ch == "'":
                j = skip_literal(line, i)
                parts.append(line[i:j])
                i = j
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    return "".join(parts), r, i
                depth -= 1
            parts.append(ch)
            i += 1
        parts.append("\n")
        c = 0
        r += 1
    return "".join(parts), r, -1


def split_args(text):
    """Top-level comma split of an argument list, quotes and nested parens respected."""
    args = []
    cur = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"' or ch == "'":
            quote = ch
            cur.append(ch)
            i += 1
            while i < len(text):
                cur.append(text[i])
                if text[i] == "\\" and i + 1 < len(text):
                    cur.append(text[i + 1])
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    args.append("".join(cur))
    return args


def norm(text):
    """One line, no quotes, truncated: what a default reads as in a table cell."""
    text = " ".join(text.split())
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if len(text) > 40:
        text = text[:37] + "..."
    return text or "?"


def guess_default(line, start, tail):
    """The value a bare getenv() takes when the variable is unset; `?` when only code decides."""
    if line[:start].rstrip().endswith("!"):
        return "1"
    found = RE_NULLPTR.match(tail)
    if found:
        return "0" if found.group(1) == "!=" else "1"
    found = RE_TERNARY.match(tail)
    if found:
        return found.group(1)
    if RE_BOOLISH.match(tail):
        return "0"
    return "?"


def guess_type(tail):
    """The C type a bare getenv() result is converted to, from the expression that follows."""
    if not tail:
        return "?"
    if "atoi" in tail or "std::stoi" in tail:
        return "int"
    if "atoll" in tail or "strtoll" in tail:
        return "i64"
    if "atof" in tail or "strtod" in tail or "std::stod" in tail:
        return "double"
    if "strcmp" in tail or "std::string" in tail:
        return "str"
    if "nullptr" in tail or "NULL" in tail:
        return "bool"
    return "?"


def default_of(helper, line, start, close_line, close_col, tail):
    """(default, type) for one call: the second argument, or the pattern around a getenv."""
    if helper in C_TYPES:
        args = split_args(tail)
        if len(args) >= 2 and args[1].strip():
            return norm(args[1]), C_TYPES[helper]
        return ("0" if helper == "env_set" else "?"), C_TYPES[helper]
    after = close_line[close_col + 1:close_col + 130] if close_col >= 0 else ""
    default = guess_default(line, start, after) if close_col >= 0 else "?"
    return default, guess_type(after)


def rows_from_c(lines, rel, out, dead, file_local):
    """Append every C/C++ read site in one file; return the number of sites.

    `file_local` marks a translation unit: only there is a `static` variable provably
    file-local, so only there can an unused read be called dead.
    """
    sites = 0
    for row, line in enumerate(lines):
        if '"' not in line:
            continue
        if "env_" not in line and "getenv" not in line:
            continue
        comment = line.find("//")
        found = []
        for match in CALL_RE.finditer(line):
            if 0 <= comment < match.start():  # an example in a comment is not a read
                continue
            found.append(match)
            tail, close_row, close_col = call_tail(lines, row, match.end())
            close_line = lines[close_row] if 0 <= close_row < len(lines) else ""
            default, kind = default_of(match.group(1), line, match.start(), close_line, close_col, tail)
            out.append((match.group(2), rel, row + 1, default, kind))
            sites += 1
        if file_local and found:  # a declaration on this line belongs to the first call
            decl = DECL_RE.search(line)
            if decl:
                dead.append((found[0].group(2), rel, row + 1, decl.group(1)))
    return sites


def rows_from_py(lines, rel, out):
    """Append every Python os.environ / qe_env read site in one file."""
    sites = 0
    for row, line in enumerate(lines):
        if "environ" not in line and "getenv" not in line:
            continue
        for match in PY_CALL_RE.finditer(line):
            helper = match.group(1)
            if helper in PY_TYPES:
                kind = PY_TYPES[helper]
            elif re.search(r"\bint\s*\(\s*$", line[:match.start()]):
                kind = "int"
            elif re.search(r"\bfloat\s*\(\s*$", line[:match.start()]):
                kind = "double"
            elif re.search(r"\bbool\s*\(\s*$", line[:match.start()]):
                kind = "bool"
            else:
                kind = "str"
            default = norm(match.group(3)) if match.group(3) else "?"
            out.append((match.group(2), rel, row + 1, default, kind))
            sites += 1
    return sites


def scan_tree(root, parse_tops, out, dead, mentions):
    """One walk of the repository: parse the source trees, tokenise docs/ and bench/."""
    files = 0
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        parts = [] if rel_dir == "." else rel_dir.split(os.sep)
        top = parts[0] if parts else ""
        if not parts:  # repository root: only the trees we have work for
            dirnames[:] = [d for d in dirnames if d in parse_tops or d in ("docs", "bench")]
            continue
        if top in ("docs", "bench"):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            if top == "docs":
                bucket = "arch" if len(parts) > 1 and parts[1] == "archive" else "doc"
            else:
                bucket = "bench"
            for name in filenames:
                text = read_text(os.path.join(dirpath, name))
                if text is not None:
                    mentions[bucket].update(TOKEN_RE.findall(text))
            continue
        if top not in parse_tops:
            continue
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext not in SOURCE_EXTS:
                continue
            path = os.path.join(dirpath, name)
            text = read_text(path)
            if text is None:
                continue
            files += 1
            rel = os.path.relpath(path, root)
            lines = text.split("\n")
            if ext == ".py":
                rows_from_py(lines, rel, out)
            else:
                rows_from_c(lines, rel, out, dead, ext in TU_EXTS)
    return files


def confirm_dead(dead, root):
    """Keep only the declarations whose variable the file never mentions again."""
    by_file = {}
    for name, rel, line, ident in dead:
        by_file.setdefault(rel, []).append((name, line, ident))
    keys = set()
    for rel, items in by_file.items():
        text = read_text(os.path.join(root, rel))
        if text is None:
            continue
        for name, line, ident in items:
            word = re.compile(r"\b" + re.escape(ident) + r"\b")
            if len(word.findall(text)) <= 1:
                keys.add((name, rel, line))
    return keys


def doc_code(name, mentions):
    """`doc`, `arch`, `bench` joined by `+`, or `-` when nothing mentions the name."""
    parts = [bucket for bucket in BUCKETS if name in mentions[bucket]]
    return "+".join(parts) if parts else "-"


def counts_of(rows, dead_keys):
    """Numbers for the one-line summary: sites, names, documented, undocumented, dead."""
    names = {row[0] for row in rows}
    documented = {row[0] for row in rows if row[5] != "-"}
    bench_only = {row[0] for row in rows
                  if row[5] != "-" and "doc" not in row[5] and "arch" not in row[5]}
    return {
        "sites": len(rows),
        "names": len(names),
        "documented_names": len(documented),
        "bench_only_names": len(bench_only),
        "undocumented_names": len(names - documented),
        "dead_names": len({key[0] for key in dead_keys}),
    }


def render_text(rows):
    """The plain table: aligned columns, one row per read site."""
    if not rows:
        return ""
    width = [max(len(head), max(len(cell) for cell in column)) for head, column in zip(
        ("NAME", "file:line", "default", "type", "docs"),
        (["%s" % row[0] for row in rows],
         ["%s:%d" % (row[1], row[2]) for row in rows],
         [row[3] for row in rows], [row[4] for row in rows], [row[5] for row in rows]))]
    width[0] = min(width[0], 44)
    out = ["  ".join(head.ljust(size) for head, size in
                    zip(("NAME", "file:line", "default", "type", "docs"), width)).rstrip()]
    out.append("  ".join("-" * size for size in width))
    for name, rel, line, default, kind, doc in rows:
        out.append("  ".join(cell.ljust(size) for cell, size in zip(
            (name, "%s:%d" % (rel, line), default, kind, doc), width)).rstrip())
    return "\n".join(out)


def render_md(rows):
    """The markdown table for a document."""
    out = ["| NAME | file:line | default | type | docs |", "|---|---|---|---|---|"]
    for name, rel, line, default, kind, doc in rows:
        out.append("| `%s` | `%s:%d` | `%s` | %s | %s |" % (name, rel, line, default, kind, doc))
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="flags.py",
        description="Every environment switch in the tree: site, default, type, documentation.",
        epilog="examples:\n"
               "  flags.py --filter FLASH_ --filter QE_ --md    # the registry, as a table\n"
               "  flags.py --undocumented --filter FLASH_       # switches nobody wrote down\n"
               "  flags.py --roots src,server --filter QE_      # engine + server switches",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--md", action="store_true", help="markdown table")
    parser.add_argument("--filter", action="append", default=[], metavar="PREFIX", dest="filters",
                        help="only names starting with PREFIX; repeatable, OR")
    parser.add_argument("--undocumented", action="store_true",
                        help="only rows no docs/ and no bench/ file mentions")
    parser.add_argument("--json", dest="as_json", action="store_true", help="machine-readable output")
    parser.add_argument("--dead", action="store_true",
                        help="heuristic: only rows whose read is the only use of the variable")
    parser.add_argument("--roots", default="src", metavar="A,B", help="trees to parse (default src)")
    parser.add_argument("--root", default=None, metavar="PATH",
                        help="repository root (default: three levels above this script)")
    parser.add_argument("--version", action="version", version="flags.py %d" % VERSION)
    args = parser.parse_args(argv)

    root = args.root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if not os.path.isdir(root):
        parser.error("no such directory: %s" % root)
    roots = [part.strip() for part in args.roots.split(",") if part.strip()]
    if not roots:
        parser.error("--roots is empty")
    missing = [name for name in roots if not os.path.isdir(os.path.join(root, name))]
    if missing:
        parser.error("no such tree under %s: %s" % (root, ", ".join(missing)))

    out = []
    dead = []
    mentions = {bucket: set() for bucket in BUCKETS}
    files = scan_tree(root, set(roots), out, dead, mentions)

    merged = {}
    for item in out:
        key = (item[0], item[1], item[2])
        prev = merged.get(key)
        if prev is None:
            merged[key] = item
        elif prev[3] == "?" and item[3] != "?":  # a later call on the same line knows more
            merged[key] = (prev[0], prev[1], prev[2], item[3], item[4])
    rows = [(name, rel, line, default, kind, doc_code(name, mentions))
            for (name, rel, line, default, kind) in merged.values()]
    rows.sort(key=lambda row: (row[0], row[1], row[2]))

    dead_keys = confirm_dead(dead, root)
    counts = counts_of(rows, dead_keys)

    selected = rows
    if args.filters:
        selected = [row for row in selected if any(row[0].startswith(p) for p in args.filters)]
    if args.undocumented:
        selected = [row for row in selected if row[5] == "-"]
    if args.dead:
        selected = [row for row in selected if (row[0], row[1], row[2]) in dead_keys]

    if args.as_json:
        payload = {"roots": roots, "counts": counts, "shown": len(selected), "rows": [
            {"name": name, "file": rel, "line": line, "default": default,
             "type": kind, "docs": doc} for (name, rel, line, default, kind, doc) in selected]}
        sys.stdout.write(json.dumps(payload, indent=1, sort_keys=False) + "\n")
    else:
        text = render_md(selected) if args.md else render_text(selected)
        if text:
            sys.stdout.write(text + "\n")

    sys.stderr.write(
        "flags.py: %d files, %d sites, %d names; documented %d, bench-only %d, undocumented %d; "
        "dead candidates %d (heuristic); showing %d\n"
        % (files, counts["sites"], counts["names"], counts["documented_names"],
           counts["bench_only_names"], counts["undocumented_names"], counts["dead_names"],
           len(selected)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
