# Window metrics (W64)

`bench/w64/win_metrics.py` is the window collector for a live run: it samples the engine
stats and the broker, appends one JSON line per sample, and turns a window into the
table the docs quote. Thresholds live in `TH` at the top of the script and in this file;
measurement rules are in [BENCH.md](BENCH.md).

    python3 bench/w64/win_metrics.py --watch --out /tmp/win.jsonl --interval 5 --arm w64-pp --forever
    python3 bench/w64/win_metrics.py --from /tmp/win.jsonl --summary --tasks 120
    python3 bench/w64/win_metrics.py --from pp.jsonl base.jsonl --arm w64-pp --arm w64-base \
        --report --tasks 120 > /tmp/win-table.md

## What each number is

| field | source | meaning |
|---|---|---|
| `tps` | `history[].dec`, one bucket per second | tokens decoded per second across all slots; mean/p50/p95 over the 1 s buckets, not over samples |
| `rate10`, `rate60` | `rate.tok_s_10/60` | the server's own smoothed view, for cross-check only |
| `tokens/step`, `AL` | `rate.tokens_per_step` = `gen_tokens/seq_steps` | acceptance length: tokens produced per sequence step. MTP with k=2 lands at ~2.4-2.5 |
| `al_win` | d(`gen_tokens`)/d(`seq_steps`) | the same over the sample window; the two counters move unevenly, so at 3-5 s it is noise - never quote it as AL |
| `ctx` | sum of `engine.slots[].pos` vs `pool_tokens` | live context in the pool; `cap sum` is the sum of the slot caps |
| `fill` per slot | `pos/cap` | occupancy of that slot's KV. With `slots_dynamic.dynamic` the cap grows with the conversation, so 95-99 % is the design, not a leak |
| `queue`, `q` | `slots_dynamic.queued`, `history[].queued` | requests waiting for a slot |
| `evict`, `pause`, `move`, `grow` | `engine.events` deltas | evictions, preemptions, KV moves, slot growth - per minute over the window |
| `power`, `util` | `gpus[].power`, `gpus[].util` | watts and SM utilisation; `per gpu 97/7` means one card does the work |
| `ram`, `arch`, `exp` | `host_memory` | free RAM, archive budget and usage, host-backed expert weights |
| `st`, `psi`, `swap-in` | `host_memory.pressure` | pressure stage 0-4, PSI some avg10, swap-in MB/s |
| `broker` | `:8096/v1/metrics` | `agents_running`, `leases_active`, `requests_active` |

## Thresholds that mean "bad setup"

| threshold | set at | why it is bad |
|---|---|---|
| slot fill >= 90 % | `TH.fill_hi` | with static slots the slot is about to hit its cap; with dynamic slots it is a warn unless the window also evicted or preempted |
| sum(cap) > pool_tokens | `TH` overcommit | the pool cannot hold the slots it promised; eviction follows |
| ctx > 90 % of pool | `TH.pool_hot` | no room to grow; the next long conversation evicts someone |
| host-backed experts > 0.05 GB | `TH.experts_gb` | expert weights are read over PCIe; decode stalls and tps drops |
| preemptions > 0 | `events.pause` | a slot was paused to make room: the window is oversubscribed |
| evictions >= 1/min | `TH.evict_pm` | conversations are pushed out of the pool |
| queue max >= 2 or > 25 % of samples | `TH.queue_bad`, `TH.queue_share` | agents wait; with 8 agents on 4 slots this is the first number to fail |
| pressure stage >= 4 or exhausted | `TH.pressure_bad` | the host is shaving the archive and pinned prefixes; a long run loses its cache |
| PSI some avg10 >= 5 % | `TH.psi_bad` | real memory stalls, not just a warm page cache |
| free above margin < 5 GB | `TH.ram_low_gb` | the next archive copy or prefill has nowhere to go |
| AL < 2.0 (warn under 2.2) | `TH.al_min` | the drafter is mostly rejected: the MTP win is gone |
| broker requests > active slots | `broker_q` | queueing at the broker, not in the engine |
| step_ms > 250 | `TH.step_ms_max` | steps are slow even at low load |

`--summary` ends with one `verdict` line: `BAD SETUP: ...` lists every crossed
threshold, `OK` plus `warn:` lists the soft ones. The same judgement is in the
`verdict` column of `--report`.

## Reading a window

1. `AL` first: an arm that loses acceptance length loses tps a few minutes later.
2. `queue`, `evict`, `pause`: do they say the pool is the binding constraint for the
   number of agents the arm claims? That is the 8-agent question.
3. `fill` per slot and `ctx`: headroom for the next conversation.
4. `power`/`util` against `tps`: are the cards busy for the tokens they deliver.
5. `pressure`, `ram`, `arch`: long-run health. A window that is fine for 15 min and
   climbs a pressure stage every hour will not hold eight agents overnight.

## Notes

* A window under ~60 s cannot judge anything but queueing and preemptions: p95 needs
  a few hundred 1 s buckets.
* `--tasks N` is the number of finished tasks in the whole window. For an arm with
  several runs it is split evenly, so pass the count per run, not the campaign total.
* `--log docker:gpu-broker-qengine` (or `--log PATH`) adds `rows/step`, `accepted %`,
  `lookup %`, prep wait and the per-request `[chat]` tok/s from the server log.
* JSONL shape: one `meta` line per file, then one `sample` per interval with `ts`,
  `iso`, `rate`, `engine` (slots with fill), `events`, `session`, `delta`, `gpus`,
  `host`, `broker`, `log`, `flags`.
* `--self-test` checks the sampler, the flags, the verdict and the report on
  synthetic samples; it needs no network and exits 1 on a failure.
