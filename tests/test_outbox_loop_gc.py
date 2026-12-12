import asyncio
import gc
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import outbox

for _ in range(12):
    loop = asyncio.new_event_loop()
    outbox.outbox_for(loop)
    loop.close()
    del loop
gc.collect()
assert len(outbox._boxes) == 0, len(outbox._boxes)
print("ok")
