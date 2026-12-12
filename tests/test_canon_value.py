import ast
import json
import os
import re

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server", "app.py")).read()
tree = ast.parse(SRC)
keep = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("_canon_json", "_canon_value"):
        keep.append(node)
    if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("_PY_LIT", "_PY_LIT_JSON") for t in node.targets):
        keep.append(node)
ns = {"re": re, "json": json, "CANON_LITERALS": True}
exec(compile(ast.Module(body=keep, type_ignores=[]), "canon", "exec"), ns)
canon = ns["_canon_value"]
fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


check(canon("True") == canon("true") == "true", "client JSON literal equals the model's Python literal")
check(canon("False") == "false" and canon("None") == "null", "false / null")
check(canon(" True\n") == " true\n", "surrounding whitespace is kept")
check(canon("True") != canon(" True"), "whitespace still distinguishes")
for s in ("Truex", "TRUE", "true1", "xTrue", "True False", "Nonee", "'True'", '"True"', "1", "0", "", "text True", "True,"):
    check(canon(s) == s or s in ("",), "not a bare literal, kept as written: %r" % s)
check(canon('{"b": 1, "a": 2}') == canon('{"a": 2, "b": 1}'), "object keys sorted")
check(canon('{"a": True}') == '{"a": True}', "invalid JSON kept as written")
check(canon("[3, 1]") != canon("[1, 3]"), "array order matters")
check(canon('{"a": "True"}') != canon('{"a": true}'), "string True inside JSON stays distinct from a boolean")
check(canon("1") != canon("1.0"), "numbers exactly as written")
if fails:
    raise SystemExit(1)
print("test_canon_value: ok")
