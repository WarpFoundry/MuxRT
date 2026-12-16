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

## CUDA submission during cooperative prefill

[Probe](probe.json.gz) and [repeat](repeat.json.gz) keep the dad1dbf8 host,
tuning and split decode fixed. Only the worker changes from 61fb809b to
5947a861. The latter overlaps submission with one outstanding layer during
untimed polling. Foreground turn time counts each batch once, from shared
dispatch to the last receipt. It excludes queueing and client delivery.
Both reports passed token comparison and all eight sampled peaks were 6396 MiB.

| Seed | Period ms | Mean turn ms | Within 24 ms / 128 | P95 ms | Background during arrivals | Full background tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 20261225 | 24 | 21.412 → 21.242 | 54 → 83 | 29.145 → 25.403 | 82 → 89 | 670.08 → 670.68 |
| 20261226 | 24 | 21.420 → 21.255 | 61 → 75 | 28.337 → 25.554 | 84 → 86 | 668.25 → 671.97 |
| 20261225 | 20 | 21.446 → 21.432 | 2 → 3 | 109.324 → 110.179 | 43 → 43 | 669.24 → 667.88 |
| 20261226 | 20 | 21.558 → 21.441 | 2 → 5 | 112.996 → 108.213 | 43 → 43 | 670.80 → 667.06 |

At 20 ms foreground service alone exceeds the period. Both arms reach
five unfinished earlier groups. At 30 and 40 ms every mean turn improved
but tail latency varied. A hint just after a poll may wait for an extra
layer. The service comparisons do not establish a bound on handoff time.

Use the same exports as above. Build the new worker with the same CUDA,
cuBLAS, CUTLASS and FlashInfer settings as the original. Copy SPLIT_CATALOG
to PIPE_CATALOG and update only the worker paths and hashes.

```sh
python "$T/check_sustained_openings.py" "$r/probe.json.gz" "$r/repeat.json.gz"
python extensions/dense-cuda/tests/decode_handoff.py "$PIPE_CATALOG"
for seed in 20261225 20261226
do
    python "$T/sustained_openings.py" "$NEW" "$NEW" "$SPLIT_CATALOG" "$QWEN" "$SMOL" "result-$seed.json" --alternate "$PIPE_CATALOG" --fixed --seed "$seed"
    python "$T/check_sustained_openings.py" "result-$seed.json"
done
```

## Rejected CUTLASS block order

[Grouped](grouped.json.gz) keeps the service and input packets of the
20261225 probe, with 5947a861 as the baseline worker. For direct BF16
expansions with at least four output channels per input channel and 1–32
live rows in the last 64-row group above 256 tokens, the experiment
replaced the square alternate with a four-way CUTLASS threadblock swizzle
on the existing 32 × 128 tile. The primary tile and cuBLAS stayed eligible.
Each foreground group had 263 input tokens.

| Period ms | Mean turn ms | Within 24 ms / 128 | P95 ms | Background during arrivals |
|---|---:|---:|---:|---:|
| 40 | 20.922 → 20.917 | 104 → 108 | 24.844 → 24.882 | 649 → 653 |
| 30 | 20.896 → 20.958 | 108 → 101 | 24.482 → 25.145 | 309.75 → 307 |
| 24 | 21.169 → 21.289 | 82 → 69 | 25.335 → 25.390 | 95 → 87 |
| 20 | 21.366 → 21.452 | 5 → 4 | 110.127 → 109.510 | 44 → 43 |

All output tokens matched and sampled peaks stayed at 6396 MiB. This
single ABBA run did not establish an end-to-end benefit. The candidate
was dropped. For reproduction in a separate ac0a4648 checkout, apply
the archived [experimental diff](grouped.patch.gz) with
`gzip -dc "$r/grouped.patch.gz" | git apply`, rebuild the worker and
repeat the previous section with seed 20261225. Use the unmodified
pipeline catalog as the first worker and the rebuilt one as the alternate.
To verify the archived runs without rebuilding, run
`python "$T/check_sustained_openings.py" "$r/probe.json.gz" "$r/grouped.json.gz"`.
