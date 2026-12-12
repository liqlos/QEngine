#!/usr/bin/env python3
"""The real server/app.py main() with NVML stubbed (no GPU on this run); everything else is the production code path."""
import os
import sys
import types

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "server"))
nv = types.ModuleType("pynvml")


def _no():
    raise RuntimeError("NVML disabled in the stress run")


nv.nvmlInit = _no
sys.modules["pynvml"] = nv
import app  # noqa: E402

if os.environ.get("QE_STRESS_AUDIT"):
    import hashlib
    import json
    import threading
    _seen = {}
    _lk = threading.Lock()
    _orig = app.Generator.encode

    def _audit(self, text):
        ids = _orig(self, text)
        key = hashlib.sha1(text.encode()).hexdigest()
        cur = list(ids)
        dec = self.tok.decode(cur, skip_special_tokens=False)
        with _lk:
            prev = _seen.setdefault(key, cur)
            if dec != text or prev != cur:
                with open(os.environ["QE_STRESS_AUDIT"], "a") as f:
                    f.write(json.dumps({"decode_equals_text": dec == text, "n": len(cur), "n_prev": len(prev), "thread": threading.current_thread().name,
                                        "text": text, "dec": dec, "ids": cur, "prev_ids": prev}) + "\n")
                _seen[key] = cur
        return ids

    app.Generator.encode = _audit


if os.environ.get("QE_STRESS_FINISH_LOG"):
    _orig_end = app.Generator.session_ended

    def _ended(self, key):
        res = _orig_end(self, key)
        with open(os.environ["QE_STRESS_FINISH_LOG"], "a") as f:
            f.write("%s %s\n" % (key, res))
        return res

    app.Generator.session_ended = _ended


if __name__ == "__main__":
    app.main()
