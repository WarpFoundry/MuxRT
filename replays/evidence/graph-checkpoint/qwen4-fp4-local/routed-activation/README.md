# Rounding routed activations in matrix prefill

The candidate answered 249 of 384 frozen development questions correctly.
It still missed six that both Flare runs answered correctly. Keep the
default worker unchanged. The held-out set was excluded.

## Development

Each row uses the same development prompts. The two [Flare passes](../gb206-replay/)
scored 247 and 240. A higher total cannot establish per-question parity.

| MuxRT path | Correct | Missed first | Missed second | Missed both |
|---|---:|---:|---:|---:|
| Native default | 245 | 20 | 12 | 9 |
| Matrix grid | 234 | 22 | 20 | 12 |
| Matrix with router alignment | 238 | 18 | 14 | 8 |
| Matrix with scaled route product | 241 | 20 | 21 | 15 |
| Matrix with routed activation rounding | 249 | 14 | 10 | 6 |

[Ordered results](quality.json) show 19 gains and 11 losses relative
to the preceding Product experiment. Relative to the native default
the candidate [gained 17 and lost 13](candidate.json). All comparisons
use greedy top-one answers. No routing rule depends on prompt identity.

## Installed service

The two fresh processes used the [same plan, host and client](service/binaries.sha256)
as the [earlier pinned runs](../pinned-preload/). Only the worker changed.
Each process ran five rounds with two warmups per length per round. The
table pools ten measured observations per configuration and length.
Each cell lists earlier pinned service / rounded matrix candidate.
The [paired comparison](service/paired.json) matches input and round
across separate sessions. It is not an alternating comparison with Flare.

| Prompt | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---|---:|---:|---:|
| 16 | 39.00 / 38.04 | 39.44 / 38.38 | 76.54 / 75.22 |
| 128 | 155.08 / 139.03 | 155.46 / 139.51 | 67.11 / 69.73 |
| 512 | 558.74 / 343.42 | 559.32 / 343.96 | 70.90 / 71.34 |

The candidate repeated all 45 token sequences and returned log
probabilities in its second run. Both runs matched the native candidate
IDs. Against the earlier pinned service, [12 of 15 measured sequences
changed](service/sequences.json). The 15 decode intervals therefore
include different work. The two candidate processes reached their first
warmup token after 71.61 and 35.99 seconds. Scope swap sampled zero.

The [same native executable](speed.json) used for development scoring
also ran two independent speed passes, matching IDs, winning scores
and cache counters. Native first steps at 512 tokens were 341.99 and
343.42 ms. Historical [Flare](../gb206-replay/) 512-token service TTFT
was 281.97 ms. The schedules were collected separately, and the previous
precision and repeatability questions remain open.

## Matched first-layer replay

A native CUDA probe captured the 128- and 256-token prefixes of development
row 212 using the [Product schedule](../joint-tiles/). The prefixes overlap.
The [offline GB206 driver](../fused-order/) received exactly the same hidden
rows, expert IDs and normalized FP32 route coefficients for each comparison.
The activations entering the first expert layer and route coefficients
were also identical between trials. Route files include later layers, whose
IDs can diverge. Only first-layer IDs are used. The comparison covers both
128-expert partitions and preserves original slot order.

The candidate rounds gate and up projection results to BF16 and rounds
SiLU to BF16 before multiplying by the rounded up value. The sigmoid and
its multiplication by the gate use FP32. The shared branch is unchanged.
The [driver](compare.inc) checks the original down scale after accounting
for the packed exponent bias in the [existing audit](../verify-scales.cpp).
No checkpoint bytes, weight types, global gains or block scales changed.

| Observed BF16 words or rows | Product | With routed rounding |
|---|---:|---:|
| Different activation words out of 1,572,864 | 633,327 | 1,124 |
| Different weighted output words out of 6,291,456 | 3,563,754 | 38,051 |
| Identical activation rows out of 3,072 | 0 | 2,146 |
| Identical weighted output rows out of 3,072 | 0 | 2,063 |

Of 2,146 routes with identical intermediate activations, 406 output
words still differed. The first-layer mismatch therefore extends beyond
activation rounding. Comparisons include signed zeros. The two prefixes
do not establish general agreement across the model.

## Counters and verification

Each text row lists token count, partition, active routes, nonzero
reference activation words, unequal activation words, matching activation
rows, matching output rows, output differences on matching activations,
five output mismatch counts, sixteen activation mismatch counts and
relative L2 output error. The first output count uses Product arithmetic.
The remaining four vary where the global scale, coefficient and down
output are rounded. The host activation sweep uses bit flags 1 for gate,
2 for up, 4 for SiLU and 8 for sigmoid rounding. Host and GPU exponentials
can differ. The table uses actual GPU activations.

Use `bash check.sh` for archived counters and scoring. On SM120a with
CUDA_HOME set, use `bash replay.sh MODEL LAYOUT DEVELOPMENT.json CORE`.
The replay checks hashes before loading the isolated kernels. Raw captures
stay temporary. Only the native worker runs the development questions.

Use `bash check-service.sh` to check both archived service runs and
`bash service.sh MODEL` to build and run the isolated worker twice on
the same hardware. The development and timing experiments use no
Flare code in the native engine.
