# bench/stress

End-to-end stress of the real `server/app.py` (uvicorn, real tokenizer and chat template) on a fake engine. CPU only, no GPU.

- `fake_engine.c`: the ctypes API of `server/engine.py` with deterministic fake tokens, per-step latency, slot limits, prefix cache with archive, 503 refusals (`QE_FAKE_BUSY_PCT`). Reply = script chosen by hash of the prompt.
- `make_scripts.py`: 80 scripted replies (text and Qwen XML tool calls) built with the real tokenizer, plus a catalog the client checks against.
- `stress.py`: agent-like client mix (multi-turn tool conversations, OpenAI and Anthropic, stream and not, aborts, cancels, identical retries, compaction rewrites, 120-300 KB tool results, session finish, restarts with SIGTERM/SIGKILL alternating). Checks: exact reply text/tool call, SSE order, finish reasons, no 500, same prompt same reply, corpus files valid after every restart, stats consistency, RSS/threads/fds.
- `crosstalk.py`: concurrent distinct large prompts, every reply must belong to its own request.
- `matrix.py`: short stress run per off-switch combination.

    python3 bench/stress/stress.py --minutes 35 --convs 7 --restart-every 5 --out /tmp/qe-stress
    python3 bench/stress/crosstalk.py --out /tmp/qe-xt
    python3 bench/stress/matrix.py --minutes 1.5 --out /tmp/qe-matrix

Use a python with fastapi, uvicorn, tokenizers, httpx, numpy. The server runs with `HOME=<out>/home`.

## Full stack: broker, server and fake engine

`stress.py --broker` puts the real GPU broker (its `tests/stress/broker_main.py` stand on a temporary port, config and state, never the live service) in front of the server. Clients speak OpenAI chat completions to the broker with `x-session-id` (every third conversation also sends `x-broker-seat: owner`); the server runs with `--served-name qwen4-35b-a3b-qengine` so the broker reads its capacity. Set `BROKER_ROOT` if the broker checkout is not at `~/Projects/homelab/ai/broker`.

    python bench/stress/stress.py --broker --minutes 62 --convs 8 --restart-every 6 --out /tmp/qe-full

Extra checks after the clients stop: no seats, queue, waiters, leases or reservations left in the broker; the broker's own violation log empty; every seat the broker released produced one finish notice, and the server never received more finishes than were sent (`finish.log`); broker RSS, threads and descriptors are sampled like the server's. A 409 with `Retry-After` from the broker (queue wait expired) counts as busy and is retried. `STRESS_ABORT_ONLY=stream|nonstream|none` limits client-side aborts to one kind; `STRESS_BROKER_WRAPPER` runs the broker through a wrapper script (debugging hooks).
