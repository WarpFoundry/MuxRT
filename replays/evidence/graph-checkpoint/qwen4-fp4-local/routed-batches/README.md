# Scheduling routed batches with BF16 activations

The same native service ran from the original nine Qwen4 FP4-Local shards on
an RTX 5060 Ti. AxonMill cebb79d emitted [the W4A16 plan](a16.json) with
the same residency, KV, source digests and 512-row grant as the
[first-route A4 plan](../first-route/first.json). Only the prefill activation
policy changes. An absent `routing.prefill_activation` means BF16. Both use
BF16 decode activations, FP32 recurrent state and E4M3 KV with unit scale.

```sh
# In the independent AxonMill checkout
python3.12 -m axonmill.compilers.mixed_plan "$CHECKPOINT" "$PLAN" \
  --device-mib 14848 --host-mib 7383 --placement min-host --fit-prompt 512 \
  --kv-dtype float8_e4m3fn --moe-prefill bf16 --fixed-order first-route
```

The [updated worker](https://github.com/WarpFoundry/MuxRT/commit/aad15371)
shares a resident expert's decoded weight vector across four assignments
in the same wave. The input rows can be noncontiguous. Intermediate rows
are in wave order, and the down projection scatters results to their
original token and rank slots. The native test exercises all three index
spaces plus a singleton in the same wave under both activation policies.
No additional persisted weights or work buffers are required.

## Service measurements

Use the [service procedure](../lookup-tiles/#reproduction) with first.json
for w1 and n1, then a16.json for a16first and grouped. Use the specified
[binaries](binaries.sha256) in separate fresh processes. The control commit
is 31ba453c. The w1 experiment only changed the projection tile constant
from 8 to 16 in that revision. It increased the 128-token median by 13%,
so the default stays at 8. Each process collected five rounds with two
warmups and one measured request at each length per round. The table shows
median client time to first token in milliseconds and decode tokens/s.

| Run in order | Input 16 | Input 128 | Input 512 |
|---|---:|---:|---:|
| [w1, A4 with 16 rows](w1.json) | 185.17 / 52.50 | 769.88 / 54.53 | 2155.46 / 44.46 |
| [n1, A4 with 8 rows](n1.json) | 206.84 / 52.12 | 681.28 / 53.85 | 2236.08 / 43.41 |
| [a16first, W4A16 control](a16first.json) | 184.06 / 52.39 | 856.67 / 50.61 | 3028.21 / 43.83 |
| [grouped, W4A16](grouped.json) | 176.12 / 51.29 | 718.61 / 51.34 | 2372.40 / 46.20 |
| [grouped repeat](grouped2.json) | 167.59 / 57.95 | 712.31 / 55.04 | 2402.87 / 47.83 |
| [control repeat](a16second.json) | 176.56 / 52.63 | 817.53 / 54.58 | 2920.50 / 47.70 |

Grouping reduced the 512-token median by 21.7% in the first pair and
17.7% with the launch order reversed. The first pair’s 16-token
decode rate fell by 2.1%. The repeat improved it by 10.1%. The measurements were sequential and sensitive
to machine load. All four W4A16 launches reproduced the same 720 token IDs and
log probabilities. Both A4 runs matched the earlier first-route trace.
Device-stream prefill and 15-token decode durations are in each summary.
Resource files report process-tree samples, including missing counters.
GPU identifiers in the recorded traces are normalized to GPU-0.

## Frozen panels

| Split | A4 correct | W4A16 correct | Same ID | Newly correct | Newly wrong |
|---|---:|---:|---:|---:|---:|
| [Development](questions-compare.json) | 246 | 245 | 324 | 19 | 20 |
| [Holdout](holdout-compare.json) | 247 | 248 | 321 | 16 | 15 |

Each panel contains 384 questions. The W4A16 workers returned byte-identical
response files for both [development](group-questions-compare.json) and
[holdout](group-holdout-compare.json). The A4 control uses the archived answers
also reproduced by [first-route](../first-route/accuracy.json). Equal total
accuracy hides 35 lost answers in each direction. The token tables keep
question IDs, answer IDs and both emitted IDs in frozen order.

The [local Flare diagnostic](../local-greedy/) recorded 33 correct answers
missed by A4. The W4A16 service still missed nine of those development items
and six holdout items. **Fifteen is only a lower bound.** The archived
Flare summary does not identify which previously correct MuxRT answers
Flare also got right. The reference varied across identical requests.
Neither the accuracy data nor the sequential service runs establish
release parity. Run `bash check.sh` here to verify the recorded comparisons.

## Short groups on RTX 5060 Ti

Keep four-row groups with singleton tails. Sharing a decoded weight vector
across two or three assignments did not consistently improve service
latency. The experimental change was removed. All four W4A16 runs matched
the archived grouped trace for every token ID and log probability.
The table reports median TTFT in ms and decode tokens/s in execution order.

| Run | 16 | 128 | 512 |
|---|---:|---:|---:|
| Control | 168.9 / 57.52 | 695.7 / 54.89 | 2401.0 / 47.62 |
| Short groups | 187.1 / 50.01 | 858.7 / 42.53 | 2849.7 / 38.71 |
| Short groups | 178.5 / 57.01 | 696.8 / 54.19 | 2399.9 / 45.87 |
| Control | 169.8 / 52.67 | 717.5 / 50.68 | 2405.9 / 46.43 |

Run `bash tails/check.sh` here to verify the four raw traces. For a fresh
replay use commit 9ba9b5ef and the A16 procedure above. Apply
[tails/candidate.patch.gz](tails/candidate.patch.gz) only to a separate
experimental checkout using `gzip -dc … | git apply -`. The expanded
native replay compares groups of two plus three, three plus two and four
plus one with serial execution under both activation policies. These
measurements compare two MuxRT workers only.
