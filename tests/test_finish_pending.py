import ast
import os
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "server", "app.py")).read()
fn = next(m for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "Generator"
          for m in n.body if isinstance(m, ast.FunctionDef) and m.name == "drain_finish")
ns = {"FINISH_WAIT": True}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "df", "exec"), ns)
drain = ns["drain_finish"]

state = {(1, 10): None, (2, 20): True, (3, 30): False}
calls = []


class Eng:
    def mark_finished(self, slot, used):
        calls.append((slot, used))
        return state[(slot, used)]


g = types.SimpleNamespace(finish_q=[(1, 10), (2, 20), (3, 30)], finish_wait=[], cv=threading.Condition(), engine=Eng())
drain(g)
assert g.finish_wait == [(1, 10)] and g.finish_q == [] and len(calls) == 3, (g.finish_wait, calls)
calls.clear()
drain(g)
assert calls == [(1, 10)] and g.finish_wait == [(1, 10)], calls
state[(1, 10)] = True
calls.clear()
drain(g)
assert calls == [(1, 10)] and g.finish_wait == [], (calls, g.finish_wait)
calls.clear()
drain(g)
assert not calls
g.finish_q = [(1, 10)]
state[(1, 10)] = None
drain(g)
state[(1, 10)] = False
drain(g)
assert g.finish_wait == [], "the slot was reused: the pending entry is dropped"
print("test_finish_pending: ok")
