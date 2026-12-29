# Host-backed placement on RTX 5060 Ti · 2026-12-29

[AxonMill 9eb9e29](https://github.com/WarpFoundry/AxonMill/commit/9eb9e29)
generated [this plan](plan.json) directly from the pinned checkpoint.
Only allocation fields changed from [the existing plan](../tier-a4-plan.json).
The [native worker](../vector-projections/binaries.sha256) is identical
to the combined projection and read-ahead worker (SHA-256 starting
`24953d34`). No code, weight, routing, activation, chunk or state precision
change is involved in switching between these two plans.

| Allocation | Previous | Compact host backing |
|---|---:|---:|
| Device grant (MiB) | 12,288 | 14,848 |
| Host grant (MiB) | 11,231 | 7,316 |
| Fixed experts per layer | 101 | 159 |
| Replaceable device slots | 1,146 | 343 |
| Host slots | 6,200 | 3,880 |

The compact allocation uses more device memory. At least 320 replaceable
slots accommodate a worst-case decode pass across 40 layers. This bound
does not guarantee hits in the next pass.

The previous allocation timed out after 300 s on development request 40
(ID 304) in one attempt. The compact run restarted at the beginning.
No responses were carried over. Host load varied, so the restart cannot
establish the cause of the timeout.

## Reproduce

In AxonMill, export to a fresh PLAN path using the original CHECKPOINT.

```sh
python3.12 -m axonmill.compilers.mixed_plan "$CHECKPOINT" "$PLAN" \
  --device-mib 14848 --host-mib 11264 --placement min-host --chunk 24 \
  --kv-dtype float8_e4m3fn --moe-prefill nvfp4
```

Follow the [native build and import procedure](../batched-prefill/#reproduction)
using this PLAN, then use the [frozen panel scripts](../../../../benchmarks/decoder_panel/questions/).
The runtime consumes the JSON plan directly. Keep question payloads and raw
responses local. The summaries identify the frozen inputs and every
response stream by SHA-256.

## Frozen accuracy replay

Both response files were byte-identical to the original MuxRT A4
runs. The archived Flare probe was scored again against the new responses.
The [Flare results](../flare-local/#frozen-single-token-diagnostics) are
diagnostics from returned pre-sampling scores. They are not a matched greedy
baseline. The loss of individual correct answers remains unresolved.

| Split | MuxRT correct | Changed vs MuxRT A4 | Flare raw top-1 correct | Correct only for Flare raw top-1 |
|---|---:|---:|---:|---:|
| [Development](questions.json) | 246/384 | 0 | 239/384 | 18 |
| [Holdout](holdout.json) | 247/384 | 0 | 248/384 | 19 |

[Development](questions-resources.jsonl.gz) and [holdout](holdout-resources.jsonl.gz)
samples show a peak worker RSS high water of 6,493.38 MiB and peak sampled
VRAM of 14,274 MiB. The [earlier timeout](previous-timeout.log) is excluded
from both summaries. Run `bash check.sh` here to check the plan, coverage
and summary hashes. To independently regenerate the summaries use
`compare-q4-plans.sh PANEL ORIGINAL.jsonl COMPACT.jsonl` in the questions
directory with the corresponding frozen inputs and response files.

## Service measurements

The [five-round replay](compact-five.jsonl.gz) reproduced all 720 emitted
IDs and selected-token scores of the [previous allocation](../vector-projections/).
Each round warms up twice per length and measures one request per length.
TTFT is the median first-token latency. Decode rate divides 15 by the
median interval between the first and last ID. [Process samples](compact-five-resources.jsonl.gz)
show peak worker RSS of 5,681.46 MiB and 14,274 MiB of sampled VRAM,
up 2,560 MiB of VRAM from the previous plan.

| Input tokens | Previous TTFT ms | Compact TTFT ms | Previous decode tok/s | Compact decode tok/s |
|---|---:|---:|---:|---:|
| 16 | 422.72 | 225.71 | 35.22 | 48.93 |
| 128 | 1,858.38 | 1,185.65 | 36.30 | 48.36 |
| 512 | 6,197.49 | 4,534.84 | 32.42 | 40.81 |

The two allocations ran at different times under varying host load.
Some individual requests still stalled. The [summary](compact-five.json)
uses the previous Flare observations for context. Neither engine settings
nor process order were matched. No release or device-prefill conclusion
follows from this service comparison.

Reproduce with `probe-muxrt 5` as in the [earlier build instructions](../batched-prefill/#reproduction)
using this directory's plan. The native host and worker hashes match
the [combined worker run](../vector-projections/binaries.sha256).
