import ast
import asyncio
import collections
import functools
import os
import random
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import outbox  # noqa: E402

fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


def app_nodes(names, classname=None):
    src = open(os.path.join(HERE, "..", "server", "app.py")).read()
    out = []
    for n in ast.parse(src).body:
        if classname and isinstance(n, ast.ClassDef) and n.name == classname:
            out += [m for m in n.body if isinstance(m, ast.FunctionDef) and m.name in names]
        elif not classname:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
                out.append(n)
            if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets):
                out.append(n)
    return out


async def outbox_test():
    loop = asyncio.get_running_loop()
    box = outbox.Outbox(loop)
    NQ, PER = 6, 4000
    queues = [asyncio.Queue() for _ in range(NQ)]
    done = threading.Event()

    def scheduler():
        for it in range(PER // 4):
            outbox.batch_begin()
            for k in range(4):
                for qi in range(NQ):
                    box.put(queues[qi], ("s", it * 4 + k))
            outbox.batch_end()
        done.set()

    def other():
        for i in range(PER):
            box.put(queues[i % NQ], ("o", i))

    th = [threading.Thread(target=scheduler), threading.Thread(target=other)]
    for t in th:
        t.start()
    for t in th:
        await loop.run_in_executor(None, t.join)
    await asyncio.sleep(0.2)
    got = []
    for q in queues:
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        got.append(items)
    for qi, items in enumerate(got):
        s = [v for k, v in items if k == "s"]
        o = [v for k, v in items if k == "o"]
        check(s == list(range(PER)), "queue %d: scheduler items in order, none lost or doubled (%d)" % (qi, len(s)))
        check(o == [i for i in range(PER) if i % NQ == qi], "queue %d: other thread items in order" % qi)
    check(box.wakeups < NQ * PER / 8, "batching coalesces wakeups: %d for %d items" % (box.wakeups, NQ * PER + PER))
    box2 = outbox.Outbox(loop)
    q = asyncio.Queue()
    outbox.batch_begin()
    box2.put(q, 1)
    box2.put(q, 2)
    check(q.empty() and box2.wakeups == 0, "no wakeup while the batch is open")
    outbox.batch_end()
    await asyncio.sleep(0.05)
    check([q.get_nowait(), q.get_nowait()] == [1, 2] and box2.wakeups == 1, "one wakeup flushes the batch in order")
    box2.put(q, 3)
    await asyncio.sleep(0.05)
    check(q.get_nowait() == 3, "a put outside a batch is delivered at once")
    outbox.batch_begin()
    box2.put(q, 4)
    th = threading.Thread(target=lambda: box2.put(q, 5))
    th.start()
    th.join()
    await asyncio.sleep(0.05)
    check([q.get_nowait(), q.get_nowait()] == [4, 5], "an item buffered by the batch stays ahead of a later one from another thread")
    outbox.batch_end()


def prep_ns():
    ns = {"asyncio": asyncio, "functools": functools, "PREP_THREAD_BYTES": 32768, "_prep_pool": None, "_prep_inflight": 0, "time": time,
          "PREP_STATS": {"big": 0, "queued_small": 0, "inline": 0, "max_inflight": 0, "wait_ms": 0.0, "run_ms": 0.0}}
    exec(compile(ast.Module(body=app_nodes({"in_prep"}), type_ignores=[]), "in_prep", "exec"), ns)
    return ns


class Req:
    def __init__(self, n):
        self.headers = {"content-length": str(n)}


async def loop_wait(ev):
    while not ev.is_set():
        await asyncio.sleep(0.005)


async def prep_test():
    ns = prep_ns()
    in_prep = ns["in_prep"]
    main = threading.current_thread().name
    names = []

    def work(tag, delay):
        names.append((tag, threading.current_thread().name))
        time.sleep(delay)
        return tag

    check(await in_prep(Req(100), work, "small", 0) == "small" and names[-1][1] == main, "small and idle: inline on the loop")
    ticks = []

    async def ticker():
        while True:
            ticks.append(time.perf_counter())
            await asyncio.sleep(0.01)

    tk = asyncio.ensure_future(ticker())
    order = []

    async def one(tag, size, delay):
        r = await in_prep(Req(size), work, tag, delay)
        order.append(r)

    t0 = time.perf_counter()
    await asyncio.gather(one("big1", 10**6, 0.3), one("small2", 100, 0.0), one("big3", 10**6, 0.1), one("small4", 100, 0.0))
    dt = time.perf_counter() - t0
    tk.cancel()
    check(order == ["big1", "small2", "big3", "small4"], "arrival order kept behind a big request: %s" % order)
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    check(gaps and max(gaps) < 0.1, "the loop stays responsive while a big request is prepared (max gap %.3f s)" % (max(gaps) if gaps else -1))
    check(dt > 0.38, "the preparations did not overlap")
    check({n for t, n in names[1:]} == {"qe-prep_0"}, "all of them ran on the one worker: %s" % {n for t, n in names[1:]})
    check(ns["_prep_inflight"] == 0, "inflight counter back to 0")

    def boom():
        raise ValueError("bad")

    started = threading.Event()

    def slow():
        started.set()
        time.sleep(0.3)

    task = asyncio.ensure_future(in_prep(Req(10**6), slow))
    await loop_wait(started)
    task.cancel()
    await asyncio.sleep(0.05)
    check(ns["_prep_inflight"] == 1, "a cancelled waiter keeps the counter while the worker still runs")
    await asyncio.sleep(0.4)
    check(ns["_prep_inflight"] == 0, "counter back to 0 once the worker finished")
    try:
        await in_prep(Req(10**6), boom)
        check(False, "exception propagates")
    except ValueError:
        pass
    check(ns["_prep_inflight"] == 0, "counter back to 0 after an error")


def encode_test():
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("skip encode test: no tokenizers")
        return
    tp = "/home/aleksei/Projects/homelab/ai/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207/tokenizer.json"
    if not os.path.exists(tp):
        print("skip encode test: no tokenizer file")
        return
    tok = Tokenizer.from_file(tp)
    ns = {"collections": collections}

    class Ids(list):
        hint = 0
        user_at = 0

    ns["Ids"] = Ids
    ns["SENT"] = "﷑"
    ns["turn_key"] = lambda t: t
    ns["EFFORT_TAIL"] = False
    ns["_EFFORT_SEG"] = None
    exec(compile(ast.Module(body=app_nodes({"encode"}, "Generator"), type_ignores=[]), "enc", "exec"), ns)
    stub = types.SimpleNamespace(seg_lock=threading.RLock(), seg_cache=collections.OrderedDict(), seg_tokens=0, gen_turns={},
                                 im_end_nl=[], tok=tok, marks=None)
    enc = functools.partial(ns["encode"], stub)
    rng = random.Random(3)
    words = open(os.path.join(HERE, "..", "docs", "MASTER.md"), errors="ignore").read().split()
    texts = []
    for _ in range(40):
        msgs = []
        for _ in range(rng.randint(3, 25)):
            role = rng.choice(["user", "assistant", "tool"])
            body = " ".join(rng.choice(words) for _ in range(rng.randint(5, 400)))
            msgs.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, body))
        texts.append("".join(msgs))
    want = [list(tok.encode(t, add_special_tokens=False).ids) for t in texts]
    results = [None] * len(texts)
    errors = []

    def worker(ix):
        try:
            for i in ix:
                results[i] = list(enc(texts[i]))
        except Exception as ex:
            errors.append(ex)

    th = [threading.Thread(target=worker, args=([i for i in range(len(texts)) if i % 8 == k] * 3,)) for k in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    check(not errors, "no errors in concurrent encode: %s" % errors[:1])
    check(results == want, "concurrent encode equals tokenizing the whole text")
    check(sum(len(v) for v in stub.seg_cache.values()) == stub.seg_tokens, "the cache token count stays consistent")


asyncio.run(outbox_test())
asyncio.run(prep_test())
encode_test()
if fails:
    sys.exit(1)
print("test_loop_offload: ok")
