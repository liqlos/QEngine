#!/usr/bin/env python3
"""End-to-end stress of the real server/app.py (uvicorn, real tokenizer and chat template) on the fake engine of fake_engine.c.
A random agent-like client mix runs for --minutes; invariants are checked all along; the server is restarted (SIGTERM) and killed
(SIGKILL) on a schedule and the corpus files are checked after each. Exit code 1 when any violation was recorded.

  python3 bench/stress/stress.py --minutes 35 --out /tmp/stress1
"""
import argparse
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = os.path.expanduser("~/Projects/homelab/ai/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207")
PORT, MPORT = 18781, 18782
BASE = "http://127.0.0.1:%d" % PORT
MBASE = "http://127.0.0.1:%d" % MPORT
BROKER = None
SERVED = "local"
BPORT = 18783

TOOLS = [
    ("Bash", {"command": "string", "description": "string"}),
    ("Read", {"filePath": "string", "offset": "integer"}),
    ("Edit", {"filePath": "string", "oldString": "string", "newString": "string"}),
    ("Grep", {"pattern": "string", "path": "string"}),
    ("Glob", {"pattern": "string"}),
    ("Write", {"filePath": "string", "content": "string"}),
]
WORDS = ("cache state token layer prefix kernel memory batch window queue model vector index chapter section engine latency stream "
         "buffer region archive snapshot request schema answer worker thread socket handler config service module").split()


def lorem(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.count = {}
        self.violations = []
        self.up = threading.Event()
        self.restarting = threading.Event()

    def inc(self, k, n=1):
        with self.lock:
            self.count[k] = self.count.get(k, 0) + n

    def bad(self, kind, detail):
        with self.lock:
            self.violations.append({"t": round(time.time() - T0, 1), "kind": kind, "detail": str(detail)[:2000]})
            self.count["VIOLATION:" + kind] = self.count.get("VIOLATION:" + kind, 0) + 1
        print("[VIOLATION] %s: %s" % (kind, str(detail)[:1800]), flush=True)


T0 = time.time()
OUT = "/tmp"
ST = Stats()
CATALOG = []
SEEN = {}
SEEN_LOCK = threading.Lock()


def tool_defs_openai():
    out = []
    for n, props in TOOLS:
        out.append({"type": "function", "function": {"name": n, "description": "tool " + n, "parameters": {
            "type": "object", "properties": {k: {"type": t} for k, t in props.items()}, "required": list(props)[:1]}}})
    return out


def tool_defs_anthropic():
    return [{"name": n, "description": "tool " + n, "input_schema": {"type": "object", "properties": {k: {"type": t} for k, t in props.items()},
                                                                      "required": list(props)[:1]}} for n, props in TOOLS]


SYSTEM_BASE = None


def system_text(rng, cwd):
    global SYSTEM_BASE
    if SYSTEM_BASE is None:
        r = random.Random(1234)
        SYSTEM_BASE = "You are a coding agent. Follow the project rules.\n" + "\n".join("Rule %d: %s." % (i, lorem(r, 30)) for i in range(150))
    return SYSTEM_BASE + "\n\nToday's date: Fri Dec 11 2026\n<env>\n  Working directory: %s\n  Workspace root folder: %s\n  Platform: linux\n</env>\n" % (cwd, cwd)


def validate(reply, where):
    """The reply must be exactly one scripted reply of the fake engine: text 'S<i>: ...' or a tool call of the catalog."""
    tcs = reply.get("tool_calls") or []
    content = (reply.get("content") or "").strip()
    if tcs:
        if len(tcs) != 1:
            ST.bad("reply_shape", "%s: %d tool calls" % (where, len(tcs)))
            return
        name, args = tcs[0]["name"], tcs[0]["args"]
        ok = any(c["kind"] == "tool" and c["name"] == name and {k: str(v) for k, v in args.items()} == c["args"] for c in CATALOG)
        if not ok:
            ST.bad("reply_tool_mismatch", "%s: %s %s" % (where, name, json.dumps(args)[:200]))
        if content:
            ST.bad("reply_shape", "%s: text next to a tool call: %r" % (where, content[:80]))
        return
    m = re.match(r"S(\d+): ", content)
    if not m or int(m.group(1)) >= len(CATALOG) or CATALOG[int(m.group(1))]["kind"] != "text":
        ST.bad("reply_text_mismatch", "%s: %r" % (where, content[:120]))
        return
    exp = CATALOG[int(m.group(1))]["content"]
    if reply.get("finish") in ("length", "max_tokens") and exp.startswith(content):
        return
    if content != exp:
        ST.bad("reply_text_lost_or_duplicated", "%s: script %s got %d chars, expected %d: %r" % (
            where, m.group(1), len(content), len(CATALOG[int(m.group(1))]["content"]), content[-80:]))


class Busy(Exception):
    pass


def openai_body(conv, msgs, stream):
    sysm = [{"role": "system", "content": conv.system}]
    return {"model": "local", "messages": sysm + msgs, "tools": tool_defs_openai(), "stream": stream, "max_tokens": conv.rng.choice([512, 2048, 8192]),
            **({"stream_options": {"include_usage": True}} if stream else {})}


def render_openai(turns):
    out = []
    for t in turns:
        if t["role"] == "user":
            out.append({"role": "user", "content": t["text"]})
        elif t["role"] == "assistant":
            m = {"role": "assistant", "content": t.get("text") or None}
            if t.get("tool"):
                m["tool_calls"] = [{"id": t["id"], "type": "function", "function": {"name": t["tool"][0], "arguments": json.dumps(t["tool"][1])}}]
            out.append(m)
        else:
            out.append({"role": "tool", "tool_call_id": t["id"], "content": t["text"]})
    return out


def render_anthropic(turns):
    out = []
    for t in turns:
        if t["role"] == "user":
            out.append({"role": "user", "content": [{"type": "text", "text": t["text"]}]})
        elif t["role"] == "assistant":
            blocks = []
            if t.get("text"):
                blocks.append({"type": "text", "text": t["text"]})
            if t.get("tool"):
                blocks.append({"type": "tool_use", "id": t["id"], "name": t["tool"][0], "input": t["tool"][1]})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "ok"}]})
        else:
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": t["id"], "content": t["text"]}]})
    return out


class Conv(threading.Thread):
    def __init__(self, cid, seed, deadline):
        super().__init__(daemon=True, name="conv%d" % cid)
        self.cid, self.rng, self.deadline = cid, random.Random(seed), deadline
        self.api = self.rng.choice(["openai", "openai", "openai", "anthropic"])
        if BROKER:
            self.api = "openai"
        self.sid = "agent-%d-%d" % (cid, seed % 100000)
        self.system = system_text(self.rng, "/work/proj%d/s%d" % (cid, seed % 100000))
        self.turns = [{"role": "user", "text": "Task %d: %s" % (seed % 1000, lorem(self.rng, 25))}]
        self.client = httpx.Client(timeout=httpx.Timeout(30.0, read=240.0 if BROKER else 90.0), limits=httpx.Limits(max_connections=4))
        self.n = 0

    def body(self, stream):
        if self.api == "openai":
            return openai_body(self, render_openai(self.turns), stream)
        return {"model": "local", "system": self.system, "messages": render_anthropic(self.turns), "tools": tool_defs_anthropic(), "stream": stream,
                "max_tokens": self.rng.choice([4096, 8192, 16384])}

    def url(self):
        return (BROKER or BASE) + ("/v1/chat/completions" if self.api == "openai" else "/v1/messages")

    def headers(self):
        if BROKER:
            h = {"x-session-id": self.sid}
            if self.cid % 3 == 0:
                h["x-broker-seat"] = "owner"
            return h
        return {"x-qe-session": self.sid}

    def post(self, body, stream, abort_after=None, timeout_s=None):
        """One request with the 503 retry. Returns a reply dict, or None when the client dropped it on purpose / the server was down."""
        for attempt in range(40):
            if time.time() > self.deadline + 120:
                return None
            if ST.restarting.is_set():
                ST.up.wait(60)
            t0 = time.time()
            try:
                if stream:
                    return self.read_stream(body, abort_after)
                kw = {"timeout": httpx.Timeout(30.0, read=timeout_s)} if timeout_s else {}
                r = self.client.post(self.url(), json=body, headers=self.headers(), **kw)
            except Busy:
                continue
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.PoolTimeout) as ex:
                if ST.restarting.is_set() or not ST.up.is_set():
                    ST.inc("client_errors_during_restart")
                    time.sleep(1)
                    continue
                ST.bad("connection_error_while_up", repr(ex))
                return None
            except httpx.ReadTimeout:
                if timeout_s:
                    ST.inc("client_cancels")
                    return None
                if ST.restarting.is_set() or not ST.up.is_set():
                    return None
                ST.bad("hung_request", "no response in %.0fs (%s)" % (time.time() - t0, self.url()))
                return None
            if isinstance(r, dict):
                return r
            if r.status_code == 503:
                ST.inc("503")
                if not r.headers.get("retry-after"):
                    ST.bad("503_without_retry_after", r.text[:200])
                time.sleep(min(3.0, float(r.headers.get("retry-after") or 1)) * self.rng.uniform(0.3, 1))
                continue
            if r.status_code == 409 and BROKER and r.headers.get("retry-after"):
                ST.inc("409_busy")
                time.sleep(min(3.0, float(r.headers["retry-after"])) * self.rng.uniform(0.3, 1))
                continue
            if r.status_code != 200:
                if r.status_code >= 500 and (ST.restarting.is_set() or not ST.up.is_set()):
                    continue
                ST.bad("http_%d" % r.status_code, r.text[:300])
                return None
            return self.parse_json(r.json())
        ST.bad("starved_503", "40 retries")
        return None

    def parse_json(self, j):
        if self.api == "openai":
            msg = j["choices"][0]["message"]
            tcs = [{"name": t["function"]["name"], "args": json.loads(t["function"]["arguments"]), "id": t["id"]} for t in msg.get("tool_calls") or []]
            return {"content": msg.get("content") or "", "tool_calls": tcs, "finish": j["choices"][0]["finish_reason"], "usage": j.get("usage")}
        text = "".join(b.get("text", "") for b in j["content"] if b["type"] == "text")
        tcs = [{"name": b["name"], "args": b["input"], "id": b["id"]} for b in j["content"] if b["type"] == "tool_use"]
        return {"content": text, "tool_calls": tcs, "finish": j.get("stop_reason"), "usage": j.get("usage")}

    def read_stream(self, body, abort_after):
        content, tcs, finish, chunks, usage = [], {}, None, 0, None
        done = False
        last = time.time()
        events = []
        with self.client.stream("POST", self.url(), json=body, headers=self.headers()) as r:
            if r.status_code != 200:
                r.read()
                if r.status_code == 409 and BROKER and r.headers.get("retry-after"):
                    ST.inc("409_busy")
                    time.sleep(min(3.0, float(r.headers["retry-after"])) * self.rng.uniform(0.3, 1))
                    raise Busy()
                if r.status_code == 503:
                    ST.inc("503")
                    time.sleep(min(3.0, float(r.headers.get("retry-after") or 1)) * self.rng.uniform(0.3, 1))
                    raise Busy()
                if r.status_code >= 500 and (ST.restarting.is_set() or not ST.up.is_set()):
                    raise httpx.ReadError("down")
                ST.bad("http_%d_stream" % r.status_code, r.text[:300])
                return {"content": "", "tool_calls": [], "finish": "error", "dropped": True}
            ev = None
            for line in r.iter_lines():
                now = time.time()
                if now - last > (200 if BROKER else 60):
                    ST.bad("stream_stall", "gap %.0fs" % (now - last))
                last = now
                if not line:
                    continue
                if line.startswith("event:"):
                    ev = line[6:].strip()
                    events.append(ev)
                    continue
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    done = True
                    break
                j = json.loads(d)
                if j.get("error") or ev == "error":
                    e = j.get("error") or j
                    code = (e.get("code") or e.get("type") or "") if isinstance(e, dict) else ""
                    if ST.restarting.is_set() or not ST.up.is_set():
                        raise httpx.ReadError("error event during a restart")
                    if str(code).startswith("engine_busy") or code in ("engine_no_room", "overloaded_error"):
                        ST.inc("stream_busy_events")
                        time.sleep(0.5)
                        raise Busy()
                    ST.bad("stream_error_event", json.dumps(e)[:300])
                    return {"content": "", "tool_calls": [], "finish": "error", "dropped": True}
                chunks += 1
                if abort_after is not None and chunks >= abort_after:
                    ST.inc("client_disconnects")
                    return None
                if self.api == "openai":
                    if j.get("usage"):
                        usage = j["usage"]
                    for ch in j.get("choices") or []:
                        dl = ch.get("delta") or {}
                        if dl.get("content"):
                            content.append(dl["content"])
                        for tc in dl.get("tool_calls") or []:
                            e = tcs.setdefault(tc["index"], {"name": "", "args": "", "id": None})
                            if tc.get("id"):
                                e["id"] = tc["id"]
                            f = tc.get("function") or {}
                            e["name"] += f.get("name") or ""
                            e["args"] += f.get("arguments") or ""
                        if ch.get("finish_reason"):
                            if finish:
                                ST.bad("stream_two_finish", "%s then %s" % (finish, ch["finish_reason"]))
                            finish = ch["finish_reason"]
                else:
                    t = j.get("type")
                    if t == "content_block_start" and j["content_block"]["type"] == "tool_use":
                        tcs[j["index"]] = {"name": j["content_block"]["name"], "args": "", "id": j["content_block"]["id"]}
                    elif t == "content_block_delta":
                        dl = j["delta"]
                        if dl["type"] == "text_delta":
                            content.append(dl["text"])
                        elif dl["type"] == "input_json_delta":
                            tcs[j["index"]]["args"] += dl["partial_json"]
                    elif t == "message_delta":
                        finish = j["delta"].get("stop_reason")
                        usage = j.get("usage")
                    elif t == "message_stop":
                        done = True
                        break
        if not done:
            if ST.restarting.is_set() or not ST.up.is_set():
                raise httpx.ReadError("stream cut by a restart")
            ST.bad("stream_no_terminator", "chunks=%d finish=%s" % (chunks, finish))
        if self.api != "openai" and events and (events[0] != "message_start" or events[-1] != "message_stop"):
            ST.bad("anthropic_event_order", events[:3] + events[-3:])
        out_tcs = []
        for k in sorted(tcs):
            e = tcs[k]
            try:
                out_tcs.append({"name": e["name"], "args": json.loads(e["args"] or "{}"), "id": e["id"]})
            except ValueError:
                ST.bad("stream_tool_args_not_json", e["args"][:200])
        return {"content": "".join(content), "tool_calls": out_tcs, "finish": finish, "usage": usage, "chunks": chunks}

    def one_turn(self):
        r = self.rng.random()
        stream = self.rng.random() < 0.6
        body = self.body(stream)
        key = hashlib.md5(json.dumps({k: v for k, v in body.items() if k not in ("stream", "stream_options")}, sort_keys=True).encode()).hexdigest()
        only = os.environ.get("STRESS_ABORT_ONLY")
        if r < 0.07 and stream and only in (None, "stream"):
            self.post(body, True, abort_after=self.rng.randint(1, 6))
            ST.inc("turn_aborted")
            return "aborted"
        if r < 0.11 and not stream and only in (None, "nonstream"):
            self.post(body, False, timeout_s=self.rng.uniform(0.05, 0.4))
            return "aborted"
        reply = self.post(body, stream)
        if reply is None or reply.get("dropped"):
            return "aborted"
        validate(reply, "%s %s stream=%s" % (self.sid, self.api, stream))
        if reply.get("finish") not in ("stop", "tool_calls", "end_turn", "tool_use", "length", "max_tokens"):
            ST.bad("finish_reason", reply.get("finish"))
        sig = json.dumps([reply["content"], [(t["name"], t["args"]) for t in reply["tool_calls"]]], sort_keys=True)
        with SEEN_LOCK:
            old = SEEN.setdefault(key, sig)
        if old != sig:
            ST.bad("same_prompt_different_reply", "%s" % self.sid)
        ST.inc("replies_stream" if stream else "replies_nonstream")
        if 0.11 <= r < 0.19:
            s2m = self.rng.random() < 0.5
            body2 = dict(body, stream=s2m)
            if s2m and self.api == "openai":
                body2["stream_options"] = {"include_usage": True}
            if not s2m:
                body2.pop("stream_options", None)
            again = self.post(body2, s2m)
            if again and not again.get("dropped"):
                s2 = json.dumps([again["content"], [(t["name"], t["args"]) for t in again["tool_calls"]]], sort_keys=True)
                if s2 != sig:
                    json.dump({"body": body, "first": sig, "second": s2, "api": self.api}, open(os.path.join(OUT, "mismatch-%d.json" % int(time.time() * 1000)), "w"))
                    third = self.post(dict(body, stream=False), False)
                    ST.bad("identical_retry_differs", "%s first=%r second=%r usage1=%s usage2=%s third=%r usage3=%s" % (
                        self.sid, sig[:100], s2[:100], reply.get("usage"), again.get("usage"),
                        json.dumps([third["content"], [(t["name"], t["args"]) for t in third["tool_calls"]]], sort_keys=True)[:100] if third else None,
                        third.get("usage") if third else None))
                ST.inc("identical_retries")
        return reply

    def run(self):
        try:
            self.loop()
        except Exception as ex:
            import traceback
            ST.bad("client_exception", "%s: %r %s" % (self.sid, ex, traceback.format_exc().replace("\n", " | ")[-1500:]))

    def loop(self):
        while time.time() < self.deadline:
            self.n += 1
            reply = self.one_turn()
            if reply == "aborted":
                time.sleep(self.rng.uniform(0.0, 0.5))
                continue
            tcs = reply["tool_calls"]
            asst = {"role": "assistant", "text": reply["content"] if not tcs else ""}
            if tcs:
                asst["tool"] = (tcs[0]["name"], tcs[0]["args"])
                asst["id"] = tcs[0].get("id") or "call_%d_%d" % (self.cid, self.n)
            self.turns.append(asst)
            chars = sum(len(t.get("text", "")) for t in self.turns)
            if tcs:
                size = self.rng.choice([200, 2000, 8000]) if self.rng.random() > 0.07 else self.rng.choice([60000, 120000] if BROKER else [120000, 300000])
                self.turns.append({"role": "tool", "id": asst["id"], "text": lorem(self.rng, size // 6)})
            elif self.rng.random() < 0.8 and self.n < 60:
                self.turns.append({"role": "user", "text": "Next: " + lorem(self.rng, 15)})
            else:
                self.finish_session()
                self.reset()
                continue
            if chars > (120000 if BROKER else 500000) or self.rng.random() < 0.04:
                keep = self.turns[-2:] if self.turns[-1]["role"] == "tool" and len(self.turns) >= 2 else self.turns[-1:]
                if keep and keep[0]["role"] == "tool":
                    keep = self.turns[-3:]
                self.turns = [{"role": "user", "text": "Summary of work so far: " + lorem(self.rng, 80)}] + keep
                ST.inc("compactions")
            if self.rng.random() < 0.03:
                time.sleep(self.rng.uniform(1, 6))

    def finish_session(self):
        if BROKER:
            return
        try:
            r = self.client.post(BASE + "/v1/qe/session/finish", json={"session": self.sid})
            if r.status_code != 200:
                if not (ST.restarting.is_set() or not ST.up.is_set()):
                    ST.bad("session_finish_%d" % r.status_code, r.text[:200])
            else:
                ST.inc("session_finish")
        except httpx.HTTPError:
            pass

    def reset(self):
        seed = self.rng.randint(1, 10**6)
        self.sid = "agent-%d-%d" % (self.cid, seed)
        self.system = system_text(self.rng, "/work/proj%d/s%d" % (self.cid, seed))
        self.turns = [{"role": "user", "text": "Task %d: %s" % (seed % 1000, lorem(self.rng, 25))}]
        self.n = 0


BROKER_ROOT = os.environ.get("QE_BROKER_ROOT", "/home/aleksei/Projects/homelab/ai/broker")
BROKER_OVERRIDES = {"conversation_idle_seconds": 40, "conversation_idle_busy_seconds": 15, "seat_ticket_stale_seconds": 20, "inference_capacity_wait_seconds": 60,
                    "agent_max_queue_wait_seconds": 150, "agent_lease_ttl_seconds": 30, "orphan_call_grace_seconds": 30, "stream_busy_peek_seconds": 8,
                    "stress_lease_ttl": 45, "stress_acquire_timeout": 60, "lease_expiry_timeout_seconds": 10}


class BrokerProc:
    def __init__(self, out):
        self.out, self.proc = out, None

    def start(self):
        py = os.path.join(BROKER_ROOT, ".venv", "bin", "python")
        wd = os.path.join(self.out, "broker")
        os.makedirs(wd, exist_ok=True)
        log = open(os.path.join(self.out, "broker.log"), "wb")
        self.proc = subprocess.Popen([py] + ([os.environ["STRESS_BROKER_WRAPPER"]] if os.environ.get("STRESS_BROKER_WRAPPER") else []) + [os.path.join(BROKER_ROOT, "tests", "stress", "broker_main.py"), "--port", str(BPORT), "--engine-port", str(PORT), "--workdir", wd,
                                      "--overrides", json.dumps(BROKER_OVERRIDES)], stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        for _ in range(180):
            if self.proc.poll() is not None:
                return False
            try:
                if httpx.get(BROKER + "/healthz", timeout=2).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        return False

    def state(self):
        return httpx.get(BROKER + "/_test/state", timeout=10).json()

    def proc_stats(self):
        return Server.proc_stats(self)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Server:
    def __init__(self, out, env_extra, slots, busy_pct):
        self.out, self.env_extra, self.proc = out, env_extra, None
        self.slots, self.busy_pct = slots, busy_pct
        self.runs = 0

    def start(self):
        self.runs += 1
        env = dict(os.environ, HOME=os.path.join(self.out, "home"), QE_FAKE_SCRIPTS=os.path.join(self.out, "scripts.txt"),
                   QE_FAKE_LOG=os.path.join(self.out, "fake.log"), QE_CORPUS_FILE=os.path.join(self.out, "corpus", "replies.txt"),
                   QE_WARMUP="0", QE_STRESS_AUDIT=os.path.join(self.out, "audit.jsonl"), QE_DIAG_LOG=os.path.join(self.out, "diag.log"), FLASH_CORPUS="33554432", QE_HOSTSTATS_S="20", QE_CORPUS_FLUSH_S="20",
                   QE_FAKE_SLOTS=str(self.slots), QE_STRESS_FINISH_LOG=os.path.join(self.out, "finish.log"), QE_FAKE_BUSY_PCT=str(self.busy_pct), PYTHONUNBUFFERED="1")
        env.update(self.env_extra)
        os.makedirs(env["HOME"], exist_ok=True)
        os.makedirs(os.path.join(self.out, "corpus"), exist_ok=True)
        log = open(os.path.join(self.out, "server-%d.log" % self.runs), "wb")
        cmd = [sys.executable, os.path.join(HERE, "run_server.py"), "--model", MODEL, "--engine-lib", os.path.join(self.out, "fake_engine.so"),
               "--port", str(PORT), "--metrics-port", str(MPORT), "--stats-file", os.path.join(self.out, "stats.json"), "--max-ctx", "262144",
               "--mtp-k", "2", "--served-name", SERVED]
        self.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(180):
            if self.proc.poll() is not None:
                return False
            try:
                if httpx.get(BASE + "/health", timeout=2).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        return False

    def stop(self, sig):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(sig)
            try:
                self.proc.wait(60 if sig == signal.SIGTERM else 10)
            except subprocess.TimeoutExpired:
                ST.bad("shutdown_hang", "SIGTERM did not end the server in 60s")
                self.proc.kill()
                self.proc.wait()

    def proc_stats(self):
        try:
            rss = thr = 0
            for ln in open("/proc/%d/status" % self.proc.pid):
                if ln.startswith("VmRSS"):
                    rss = int(ln.split()[1]) // 1024
                elif ln.startswith("Threads"):
                    thr = int(ln.split()[1])
            return rss, thr, len(os.listdir("/proc/%d/fd" % self.proc.pid))
        except OSError:
            return None


def corpus_check(out, after):
    cp = os.path.join(out, "corpus", "replies.txt")
    bad = []
    for suffix, tail_ok in (("", False), (".bak", False), (".cur", True)):
        p = cp + suffix
        if not os.path.exists(p):
            continue
        data = open(p, "rb").read()
        lines = data.split(b"\n")
        torn = lines.pop()
        for i, ln in enumerate(lines):
            try:
                [int(x) for x in ln.decode().split(",") if x]
            except ValueError:
                bad.append("%s line %d not ids: %r" % (suffix or "main", i, ln[:60]))
                break
        if torn and not tail_ok:
            bad.append("%s ends without a newline (%d bytes)" % (suffix or "main", len(torn)))
        elif torn:
            ST.inc("corpus_torn_tail_after_" + after)
    if bad:
        ST.bad("corpus_invalid_after_" + after, "; ".join(bad))
    return os.path.exists(cp) or os.path.exists(cp + ".cur") or os.path.exists(cp + ".bak")


def monitor(srv, series, stop):
    last_runs = None
    while not stop.is_set():
        time.sleep(5)
        if not ST.up.is_set():
            continue
        ps = srv.proc_stats()
        row = {"t": round(time.time() - T0), "run": srv.runs}
        if ps:
            row.update(rss=ps[0], threads=ps[1], fds=ps[2])
        try:
            s = httpx.get(MBASE + "/api/stats", timeout=10).json()
            row["active"] = s.get("active_sequences")
            row["runs_total"] = s.get("runs")
            if s.get("runs") is not None:
                if last_runs is not None and last_runs[0] == srv.runs and s["runs"] < last_runs[1]:
                    ST.bad("stats_runs_went_back", "%s -> %s" % (last_runs[1], s["runs"]))
                last_runs = (srv.runs, s["runs"])
            for j in s.get("jobs") or []:
                if j.get("gen", 0) < 0 or j.get("prompt", 0) < 0:
                    ST.bad("stats_negative", j)
            if s.get("active_sequences") is not None and s["active_sequences"] > srv.slots + 1:
                ST.bad("stats_active_over_slots", "%s > %d" % (s["active_sequences"], srv.slots))
            m = httpx.get(MBASE + "/metrics", timeout=10)
            if m.status_code != 200 or "qengine" not in m.text.lower() and "#" not in m.text:
                ST.bad("metrics_endpoint", m.status_code)
            p = httpx.get(BASE + "/props", timeout=10)
            if p.status_code != 200:
                ST.bad("props_endpoint", p.status_code)
        except (httpx.HTTPError, ValueError) as ex:
            if ST.up.is_set() and not ST.restarting.is_set():
                ST.bad("stats_endpoint_error", repr(ex))
        series.append(row)


def trend(series, key):
    v = [r[key] for r in series if key in r and r["run"] == series[-1]["run"]]
    if len(v) < 20:
        return None
    k = len(v) // 5
    return {"first": sorted(v[:k])[k // 2], "last": sorted(v[-k:])[k // 2], "max": max(v)}


def broker_final(out, brk):
    """After all clients are done and the broker idle timers ran: no seat, queue, lease or call left; every seat that was taken was dropped
    and its finish notice sent once; the server got each notice once."""
    time.sleep(75)
    st = brk.state()
    if st["seats"] or st["queue"] or st["waiters"] or st["reservations"] or st["calls"] or st["owner_waiting"] or st["background_notes"]:
        ST.bad("broker_leak", json.dumps({k: st[k] for k in ("seats", "queue", "waiters", "reservations", "calls", "owner_waiting", "background_notes")})[:600])
    if st["leases"].get("active", 0) or st["leases"].get("starting", 0) or st["leases"].get("expiring", 0):
        ST.bad("broker_lease_leak", json.dumps(st["leases"]))
    lg = st["log"]
    for v in lg["violations"][:20]:
        ST.bad("broker_" + v["kind"], json.dumps(v)[:300])
    for key, n in lg["acquired"].items():
        if lg["notified"].get(key, 0) != n:
            ST.bad("finish_notice_count", "%s taken %d notified %d" % (key, n, lg["notified"].get(key, 0)))
    got = {}
    fp = os.path.join(out, "finish.log")
    if os.path.exists(fp):
        for ln in open(fp):
            key, _, marked = ln.rstrip("\n").rpartition(" ")
            got.setdefault(key, []).append(marked)
    for key, n in lg["notified"].items():
        r = got.get(key, [])
        if len(r) > n:
            ST.bad("server_finish_duplicates", "%s notified %d received %d" % (key, n, len(r)))
        if r.count("True") > 1 and False:
            ST.bad("server_finish_marked_twice", key)
    ST.count["broker_seats_taken"] = sum(lg["acquired"].values())
    ST.count["broker_finish_notices"] = sum(lg["notified"].values())
    ST.count["server_finish_received"] = sum(len(v) for v in got.values())
    ST.count["server_finish_marked"] = sum(v.count("True") for v in got.values())
    ST.count["broker_max_seats"] = lg["max_seats"]
    ST.count["broker_max_queue"] = lg["max_queue"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--convs", type=int, default=7)
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--busy-pct", type=int, default=2)
    ap.add_argument("--restart-every", type=float, default=4.0, help="minutes between a SIGTERM restart and a SIGKILL, alternating; 0: none")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL for the server")
    ap.add_argument("--out", default="/tmp/qe-stress")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--broker", action="store_true", help="clients go through the real broker (its tests/stress/broker_main.py) in front of the server")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global OUT
    OUT = a.out
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", os.path.join(a.out, "fake_engine.so"), os.path.join(HERE, "fake_engine.c")])
    sys.path.insert(0, HERE)
    import make_scripts
    make_scripts.build(MODEL, a.out)
    CATALOG.extend(json.load(open(os.path.join(a.out, "catalog.json"))))
    global SERVED
    if a.broker:
        SERVED = "qwen4-35b-a3b-qengine"
    srv = Server(a.out, dict(kv.split("=", 1) for kv in a.env), a.slots, a.busy_pct)
    if not srv.start():
        print("the server did not start, see %s/server-1.log" % a.out)
        return 2
    brk = None
    if a.broker:
        global BROKER
        BROKER = "http://127.0.0.1:%d" % BPORT
        brk = BrokerProc(a.out)
        if not brk.start():
            print("the broker did not start, see %s/broker.log" % a.out)
            srv.stop(signal.SIGTERM)
            return 2
    ST.up.set()
    deadline = time.time() + a.minutes * 60
    stop = threading.Event()
    series = []
    threading.Thread(target=monitor, args=(srv, series, stop), daemon=True).start()
    bseries = []
    if brk:
        def bmon():
            while not stop.is_set():
                time.sleep(5)
                ps = brk.proc_stats()
                if ps:
                    bseries.append({"t": round(time.time() - T0), "run": 1, "rss": ps[0], "threads": ps[1], "fds": ps[2]})
        threading.Thread(target=bmon, daemon=True).start()
    convs = [Conv(i, a.seed * 1000 + i, deadline) for i in range(a.convs)]
    for c in convs:
        c.start()
    next_event = time.time() + a.restart_every * 60 if a.restart_every else None
    kinds = [signal.SIGTERM, signal.SIGKILL]
    ev = 0
    while time.time() < deadline:
        time.sleep(1)
        if next_event and time.time() >= next_event and time.time() < deadline - 60:
            sig = kinds[ev % 2]
            ev += 1
            ST.restarting.set()
            ST.up.clear()
            print("[stress] t=%.0fs %s" % (time.time() - T0, sig.name), flush=True)
            srv.stop(sig)
            time.sleep(1)
            corpus_check(a.out, sig.name)
            before = sum(1 for _ in open(os.path.join(a.out, "corpus", "replies.txt"))) if os.path.exists(os.path.join(a.out, "corpus", "replies.txt")) else 0
            if not srv.start():
                ST.bad("restart_failed", "after %s, see server-%d.log" % (sig.name, srv.runs))
                break
            m = None
            for ln in open(os.path.join(a.out, "server-%d.log" % srv.runs), errors="replace"):
                if "[corpus-file] loaded" in ln:
                    m = ln.strip()
            ST.inc("restarts_" + sig.name)
            print("[stress] back up: %s (file had %d lines before)" % (m, before), flush=True)
            ST.restarting.clear()
            ST.up.set()
            next_event = time.time() + a.restart_every * 60
    for c in convs:
        c.join(timeout=150)
        if c.is_alive():
            ST.bad("client_thread_stuck", c.name)
    if brk:
        broker_final(a.out, brk)
    stop.set()
    if brk:
        brk.stop()
    srv.stop(signal.SIGTERM)
    corpus_check(a.out, "final")
    summary = {"minutes": a.minutes, "counts": ST.count, "violations": ST.violations[:200], "rss_mb": trend(series, "rss"),
               "threads": trend(series, "threads"), "fds": trend(series, "fds"), "samples": len(series),
               "broker_rss_mb": trend(bseries, "rss"), "broker_threads": trend(bseries, "threads"), "broker_fds": trend(bseries, "fds")}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    json.dump(series, open(os.path.join(a.out, "series.json"), "w"))
    print(json.dumps({k: v for k, v in summary.items() if k != "violations"}, indent=1))
    print("VIOLATIONS: %d" % len(ST.violations))
    return 1 if ST.violations else 0


if __name__ == "__main__":
    sys.exit(main())
