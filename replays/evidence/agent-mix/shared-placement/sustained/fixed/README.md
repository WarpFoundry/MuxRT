# Fixed arrivals during BF16 decode

The [original playback](../README.md) waits for background progress.
Here a separate writer submits 32 groups of four SmolLM2-1.7B-Instruct
one-token requests on an absolute clock starting 30 ms into each trial.
Four Qwen3-0.6B requests generate 320 tokens each. We keep the same BF16
weights, resident profiles and 7100 MiB pool on one RTX 5060 Ti.

Each comparison runs four fresh processes in ABBA order. Each discards
one warmup, then measures eight trials at 40, 30, 24, 20, 20, 24, 30 and
40 ms intervals. Each arm delivers 20480 background and 2048 foreground
tokens, with identical token IDs across arms within each comparison.
The 20 ms memory sampler reported 6396 MiB peaks and can miss spikes.

## Held-out comparison

[Guarded](guarded.json.gz) compares a1d674a0 and dad1dbf8 with identical
split workers and seed 20261226. The dispatcher checks waiting requests
again when forming a turn. It skips this extra handoff if any selected
request already waited at least two dispatcher ticks.

| Period ms | Within 24 ms / 128 | P95 ms | Prior groups | Background during arrivals | Max gap ms | Full background tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 40 | 106 → 110 | 24.790 → 24.793 | 0 → 0 | 644 → 640 | 34.11 → 32.43 | 673.41 → 671.04 |
| 30 | 93 → 96 | 24.966 → 25.202 | 1 → 0 | 301 → 298 | 52.71 → 26.56 | 671.88 → 670.23 |
| 24 | 8 → 56 | 52.352 → 26.371 | 2 → 1 | 106 → 81 | 53.37 → 53.76 | 669.50 → 669.77 |
| 20 | 3 → 2 | 118.287 → 115.812 | 5 → 5 | 50 → 42 | 113.49 → 122.15 | 669.51 → 665.86 |

Nearest-rank P95 counts from scheduled release through last client delivery
in a group, including writer lag (at most 0.407 ms). Prior groups counts
the most unfinished earlier groups at any release, including work in service.
Background progress averages tokens across four streams combined per trial
from first scheduled release up to, but excluding, one period after the last.
The maximum gap is between consecutive tokens in one background stream.
Full throughput includes recovery after arrivals stop.

At 24 ms, 72 groups still missed the deadline and background progress fell.
At 20 ms backlog reached five groups on both versions. These finite bursts
cannot establish sustainable throughput or starvation bounds.

## Earlier experiments and reproduction

[First](first.json.gz) compares the original host and worker with the
delivery reserve and split worker. [Queued](queued.json.gz) keeps the split
worker fixed and adds the dispatch check without the age guard. At 20 ms
background progress fell from 49 to 31 and the maximum gap grew from
153.85 to 179.59 ms. Both exploratory comparisons used seed 20261225.
Compare arms within a report because the held-out input differs.

Use the [parent setup](../README.md) for catalogs and checkpoints. Run
from the repository root with OLD and NEW pointing to the held-out builds.

```sh
T=replays/benchmarks/native_stock
r=replays/evidence/agent-mix/shared-placement/sustained/fixed
python "$T/check_sustained_openings.py" "$r/first.json.gz" "$r/queued.json.gz" "$r/guarded.json.gz"
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python "$T/sustained_openings.py" "$OLD" "$NEW" "$SPLIT_CATALOG" "$QWEN" "$SMOL" result.json --fixed --seed 20261226
python "$T/check_sustained_openings.py" result.json
```
