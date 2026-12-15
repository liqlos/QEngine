#!/usr/bin/env python3
"""Every env name the engine reads, one per line (for bench scripts that must not quote an invented flag)."""
import json, subprocess, sys
out = subprocess.run([sys.executable, "/home/aleksei/Projects/homelab/ai/qengine/bench/w64/flags.py", "--json"], capture_output=True, text=True).stdout
d = json.loads(out)
print(" ".join(sorted({r.get("name") for r in d.get("rows", []) if isinstance(r, dict) and r.get("name")})))