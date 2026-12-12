# Why the system prompt differs per OpenCode agent session (9698..9708 tokens)

Read-only analysis, 2026-12-12. Tags: [F] confirmed from a file/DB, [I] inferred.

## Verdict

The only per-session difference is the `<env>` block, which contains the agent's worktree path
(32 hex chars, written twice). Across the sessions inspected (12 newest `broker-worker` sessions, plus counts over 400) the
instruction files and the date text are byte-identical. The block sits at the END of the system text, so
~9.5k of ~9.7k tokens are a common prefix, but the engine pins the whole system region and matches it
exactly, so any 2-token difference means "no pin matches" and everything is recomputed.

## Evidence

[F] OpenCode 2.4.5 (`~/.opencode/bin/opencode`, compiled bun binary, no source on disk; read via `strings`) keeps per-session
"instruction state" in `~/.local/share/opencode/opencode.db`: tables `instruction_state` (per session
`initial_values`: key -> blob hash) and `instruction_blob` (hash -> text). Every `broker-worker` session has exactly three keys,
in this order: `core/instructions`, `core/date`, `core/environment`.
- `core/instructions`: JSON list of AGENTS.md files found by walking up from the cwd:
  `/home/aleksei/Projects/homelab/ai/AGENTS.md` (4477 tokens), `/home/aleksei/Projects/homelab/AGENTS.md` (610),
  `/home/aleksei/Projects/AGENTS.md` (651). Same hash in all 12 newest sessions (`b655b8c1...`).
- `core/date`: `Today's date: Sat Dec 12 2026` (14 tokens). Same hash all day; changes at midnight.
- `core/environment` (169..179 tokens, measured with the model's tokenizer.json):
  ```
  Here is some useful information about the environment you are running in:
  <env>
    Working directory: /home/aleksei/Projects/homelab/ai/broker/var/agents/worktrees/<32 hex agent id>
    Workspace root folder: /home/aleksei/Projects/homelab/ai/broker/var/agents/worktrees/<32 hex agent id>
    Is directory a git repo: yes
    Platform: linux
    Prefer /tmp/opencode over generic system temporary directories such as /tmp; it is pre-created and approved for external access.
  </env>
  ```
  Only the two `<32 hex>` ids differ. Hex ids tokenize to different counts; the path occurs twice, so the total moves in
  steps of 2: 169, 171, 173, 177, 179 -> prompt 9698..9708 (all even, range 10), exactly what the engine log shows.
  No branch name, agent id (other than the dir name), skill list or other per-agent text is in the system prompt.

Emitting code (minified, so no real file:line; offsets are line numbers in `strings ~/.opencode/bin/opencode`):
- env text: function `Hc` + `qf` + `KE`, strings.txt line 346734 (`Working directory: ${A.directory}`, `Workspace root folder: ${A.projectDirectory}`).
  Registered with `render.initial` = "Here is some useful information..." at line 346732-346733 (key `core/environment`).
- date: same registration, key `core/date`, `Today's date: ${D}` (line 346732).
- AGENTS.md: key `core/instructions`, class `InstructionDiscovery` (line ~346726-346730); file chain via cwd walk-up.
- Request assembly: `ZAH(...)` builds `system:[ agent.system (or default prompt), UvH(initial) ]`; `UvH` joins the rendered
  initial entries; the agent prompt is a separate first system part (strings line ~347900 region).
- Broker side: `broker/src/opencode_agent.py:34` (`WORKER_PROMPT`, constant) and `:63` (agent `broker-worker`
  `prompt` = WORKER_PROMPT + vision sentence, constant per configuration). No instructions/env override exists in
  `agent_config` (lines 36-77); worktree dir is `agent_worktree_root/<agent_id>` (`broker/src/config_loader.py:37`, `app.py:3436`).

## Rendered order and position

Server template: Qwen4 uses the model's own template, not `server/templates/qwen38_syssafe.jinja` [I] (`model_profile.py:125`
`own_template=True`; `app.py:5482`; the own template is selected unless a template is passed explicitly - not verified
against the running command line). In `<model>/chat_template.jinja` lines 120-123 the first system block is
`Reasoning effort is set to X.` + `# Tools` + tool JSON; then every message is rendered in place (lines 185-187):
each system message becomes its own `<|im_start|>system` block. If the syssafe template were used instead, system messages
merge after the tools block (`merged_system`, qwen38_syssafe.jinja ~line 77-88): same relative order.

Rendered order [F for the content, I for the join between OpenCode parts]:
1. effort line + `# Tools` + tool schemas + call-format text (~3.7k tokens together with 2.; tools are static)
2. WORKER_PROMPT block (~110 tokens, constant; vision sentence differs only by vision flag)
3. AGENTS.md x3 (4477+610+651 = ~5.74k tokens, plus a few header tokens)
4. `Today's date: ...` (14 tokens)  <- varies per day
5. `<env>...` (~175 tokens)         <- varies per session
6. first user message (task) - the pin boundary: `system_end()` = first `<|im_start|>user` (`server/app.py:2317-2324`).

Order 3-4-5 is from the key order of `initial_values` and of the definition list in the binary [I: the render order
`mf`/`UvH` follows the definition list, which matches the stored key order; not captured on the wire].

Token offsets (system total ~9700): stable text before first varying line ~9.50k (97.9%); varying tail ~190 tokens
(date+env, 2%); stable text after the last varying line: 0 (env is last; the task text follows).

## Why no pin matches [F]

`flash_capi.cpp` `pin_prefix(slot, pos)` pins `[0,pos)` where pos is the whole system end; `find_pin` (line ~2437) requires
`pins[i].toks.size() == pos` AND full equality. So prompts 9702 vs 9706 tokens never match, each new session re-prefills
~9.7k tokens and adds one more pin (log: "2 prefixes", pinned 0.37 of 0.50 GB, churning).
A side effect: `ai/AGENTS.md` is edited while agents run (14879 vs 15385 chars in two day-old sessions): that is a second,
rarer variance source; the whole AGENTS block and everything after it changes with every edit of those files.

## Smallest fixes (ranked)

A. Server-side pin boundary before the volatile tail (best; ~15 lines in `server/app.py`). [I, not implemented]
   In `system_end`, instead of the first user turn, return the token index of the first volatile marker inside the leading system
   text: the token sequence for `Today's date:` if present, else for `Here is some useful information about the
   environment` / `<env>`. The pin then holds ~9.5k tokens and is identical for all agents of a project on the same day (and,
   if the marker is `<env>` only, across days). A new session reuses it and prefills only ~190 tokens + task. Needs: boundary at a token
   start (search the token ids of the marker; verify the preceding text ends with "\n"), fall back to the old rule if absent,
   and the pin hint must still be applied (`start_begin(..., g.system_end(ids))`, app.py:3253). Savings: ~9.5k tokens
   of prefill per new session (about 97%), i.e. the full 3.7k static tools+prompt AND the 5.7k AGENTS block.
   Risk: the engine pins a linear-attention state at `pos`; a mid-system boundary is just another position, but test the state snapshot path.
B. Stabilize the path so the whole prompt is identical (no engine change). Give every agent the same cwd, e.g. run the
   opencode process in a mount namespace (`unshare -m`/bwrap bind of its worktree onto `/work`) or an identical path per
   seat (seats are 4; one fixed dir per seat slot instead of per agent id: `.../worktrees/seat0..3`, reusing the dir by
   `git worktree` reset). Then env is byte-identical per seat and the existing exact pin matches. The date still changes at midnight
   (one miss per day). Savings: ~9.7k per new session. Cost: broker change in worktree allocation; stale-path risk
   (reports/patches refer to the dir; `agent_id` != dir name). Per-seat dirs give up to 4 distinct pins, still 4x fewer misses.
C. OpenCode config: no switch found for the env block or dates (`core/environment` and `core/date` are always registered built-ins in the
   binary; the only gates seen are `discovery:false` replacements used by internal code paths and `project`/`claude`
   flags of instruction discovery). Setting `OPENCODE_DISABLE_CLAUDE_CODE*` or `"instructions"` does not remove env. Not a fix.
   Moving AGENTS.md out of the chain (worktree outside `~/Projects`) would remove ~5.7k tokens of context per agent but does
   not fix the variance (env remains) and drops project rules - not recommended.
D. Reordering the env block to the end of the whole prompt (after the user message) via a server rewrite: unnecessary, it is
   already last in the system text; A achieves the same effect without touching the message list.

## Not verified

- No wire capture of the request body (nothing dumps it; engine log has only token counts). The assembled order 3-4-5 and the
  existence of two system messages are inferred from the OpenCode binary and DB.
- Whether tool descriptions embed paths: the pins vary in steps of 2 across 169..179 env tokens, which accounts for the whole
  observed variance, so tools do not vary (only one-day sample).
- Which template the running server uses (own vs syssafe); both give the same order relative to env.
- Pins `8736`/`8728` in the log are another prompt family (different AGENTS chain, e.g. another project).
