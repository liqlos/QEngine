import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
CODE = """
import sys, types, json
nv = types.ModuleType('pynvml'); nv.nvmlInit = lambda: 1/0; sys.modules['pynvml'] = nv
sys.path.insert(0, %r)
import app, outbox
o = {'outbox': outbox.ENABLED, 'env_pin': app.ENV_PIN, 'canon': app.CANON_LITERALS, 'finish_wait': app.FINISH_WAIT,
     'prep_bytes': app.PREP_THREAD_BYTES, 'switch': sys.getswitchinterval()}
outbox.batch_begin()
o['batching'] = bool(getattr(outbox._tl, 'batching', False))
outbox.batch_end()
o['canon_true'] = app._canon_value('True')
d = types.SimpleNamespace(finish_q=[(1, 2)], finish_wait=[], cv=__import__('threading').Condition(), engine=types.SimpleNamespace(mark_finished=lambda s, u: None))
app.Generator.drain_finish(d)
o['pending'] = len(d.finish_wait)
print(json.dumps(o))
""" % SERVER


def run(env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("QE_")}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env=e)
    if r.returncode:
        print(r.stderr[-800:])
        sys.exit(1)
    return json.loads(r.stdout.strip().splitlines()[-1])


on = run({})
assert on == {"outbox": True, "env_pin": True, "canon": True, "finish_wait": True, "prep_bytes": 32768, "switch": 0.001,
              "batching": True, "canon_true": "true", "pending": 1}, on
off = run({"QE_OUTBOX_BATCH": "0", "QE_ENV_PIN": "0", "QE_CANON_LITERALS": "0", "QE_FINISH_WAIT": "0",
           "QE_PREP_THREAD_BYTES": "0", "QE_SWITCH_INTERVAL_S": "0"})
assert off == {"outbox": False, "env_pin": False, "canon": False, "finish_wait": False, "prep_bytes": 0, "switch": 0.005,
               "batching": False, "canon_true": "True", "pending": 0}, off
print("test_switches: ok")
