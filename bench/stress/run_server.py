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

if __name__ == "__main__":
    app.main()
