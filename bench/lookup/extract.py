import argparse
import collections
import json
import sqlite3
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--since-days", type=float, default=0)
a = ap.parse_args()

c = sqlite3.connect("file:" + a.db + "?mode=ro", uri=True)
q = "select distinct session_id from session_message where type='assistant' and json_extract(data,'$.model.id')=?"
args = [a.model]
if a.since_days > 0:
    q += " and time_created > (select max(time_created) from session_message) - ?"
    args.append(int(a.since_days * 86400000))
sess = [r[0] for r in c.execute(q, args)]
print(len(sess), "sessions", file=sys.stderr)
n = 0
with open(a.out, "w") as out:
    for s in sess:
        msgs = c.execute("select id,type,time_created,data from session_message where session_id=? order by time_created,seq", (s,)).fetchall()
        parts = collections.defaultdict(list)
        for mid, typ, data in c.execute("select message_id,type,data from session_part where session_id=? order by time_created,ordinal", (s,)):
            parts[mid].append((typ, data))
        items = []
        for mid, typ, tc, data in msgs:
            try:
                d = json.loads(data)
            except Exception:
                continue
            if typ in ("user", "synthetic", "system"):
                items.append(("user", d.get("text", "") or "", tc, None))
            elif typ == "assistant":
                qw = d.get("model", {}).get("id") == a.model
                reply, ctx = [], []
                for pt, pd in parts.get(mid, []):
                    try:
                        p = json.loads(pd)
                    except Exception:
                        continue
                    if pt == "reasoning":
                        reply.append(("r", p.get("text", "")))
                    elif pt == "text":
                        reply.append(("t", p.get("text", "")))
                    elif pt == "tool":
                        st = p.get("state") or {}
                        if isinstance(st, str):
                            continue
                        reply.append(("c", [p.get("name", ""), st.get("input", {})]))
                        cont = st.get("content") or st.get("output")
                        if isinstance(cont, list):
                            cont = "\n".join(x.get("text", "") for x in cont if isinstance(x, dict))
                        ctx.append(str(cont or ""))
                items.append(("asst", reply, tc, {"qw": qw, "tool_out": ctx}))
        out.write(json.dumps({"sid": s, "items": items}, ensure_ascii=False) + "\n")
        n += 1
print(n, file=sys.stderr)
