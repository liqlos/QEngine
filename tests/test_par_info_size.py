import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
eng = open(os.path.join(HERE, "..", "server", "engine.py")).read()
pairs = re.findall(r"create_string_buffer\((\d+)\)\s*\n\s*(?:self\.lib|L)\.qe_par_info\(self\.h, buf, (\d+)\)", eng)
assert len(pairs) == 2 and all(a == b and int(a) >= 8192 for a, b in pairs), pairs
cap = open(os.path.join(HERE, "..", "src", "flash", "flash_capi.cpp")).read()
assert "char x[1024]" in cap and "char y[320]" in cap
boot = {"mode": "pp", "forced": True, "why": "w" * 600, "cards": [{"n": "x" * 80, "f": 1.0}] * 4, "estimates": {str(i): float(i) for i in range(40)}}
extra = {"pipeline_prompts": 10 ** 9, "decode_calls": 10 ** 12, "decode_group_sizes": [5, 5, 5], "lookup_steps": 10 ** 15, "lookup_picked": 10 ** 15,
         "lookup_offered": 10 ** 15, "lookup_accepted": 10 ** 15, "lookup_rows": 10 ** 15,
         "pin": {"starts": 10 ** 15, "pin_full": 10 ** 15, "conv_full": 10 ** 15, "partial": 10 ** 15, "miss": 10 ** 15, "tokens_saved": 10 ** 18, "tokens_missed": 10 ** 18}}
assert len(json.dumps(dict(boot, **extra))) < 4096, len(json.dumps(dict(boot, **extra)))
print("test_par_info_size: ok")
