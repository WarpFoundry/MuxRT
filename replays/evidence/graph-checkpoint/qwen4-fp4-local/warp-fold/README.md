# Combining reductions across output channels

For each full tile (eight tokens by four channels), every warp initially
holds 32 partial output sums per lane. At distance 16 each lane keeps
the half selected by bit 4 of its lane ID and sends the other half to
its XOR partner. Repeat with distances 8, 4, 2 and 1. Each lane now owns
one output. The warp needs 31 shuffle operations for the tile instead of
160. The same pairs of finite values meet at each level of the tree.
The four warp totals still combine in the original order. No changes
to weight bytes, activation formats, state, placement or decode are needed.

## Service measurements

RTX 5060 Ti, original nine shards, [A16 plan](../routed-batches/a16.json).
Use the [service procedure](../lookup-tiles/#reproduction) with this plan,
control b2c42388 and the [recorded builds](binaries.sha256). Each fresh
process ran five rounds with two warmups per length per round. Cells give
median client TTFT in ms and subsequent decode tokens/s across 15 intervals.
Rows follow launch order. All 180 requests, including warmups, matched the
archived IDs and log probabilities.

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| fold1 | 150.04 / 60.07 | 636.50 / 56.51 | 2167.38 / 48.15 |
| base1 | 202.94 / 52.81 | 824.05 / 46.01 | 2411.57 / 40.24 |
| base2 | 165.65 / 59.12 | 708.82 / 52.48 | 2328.01 / 44.14 |
| fold2 | 155.61 / 59.31 | 638.17 / 56.75 | 2137.38 / 47.90 |

The 512-token TTFT median fell 10.1% and 8.2% in the two pairs.
The first control also ran slower on short prompts and decode. Variation
in that unchanged path limits attribution. The [Flare diagnostic](../local-greedy/)
used non-streaming server timings. The remaining gap at longer lengths
is substantial and the release comparison remains open.

## Separate GPU measurements

One [CUPTI run](../../../../benchmarks/decoder_panel/q4-speed/) per worker,
base then fold, before service timings. Use the 4096-byte marker and
[kernels.sh](../routed-batches/density/kernels.sh) on each device report
and worker trace. GPU IDs in client logs are anonymized. Times below are
summed kernel durations in ms within prefill. Projection columns cover
only channel_tile and wide joint_tile. Kernel names and counts matched.

| Worker | Tokens | BF16 | MXFP8 | All kernels |
|---|---:|---:|---:|---:|
| base | 16 | 6.23 | 16.74 | 76.64 |
| fold | 16 | 2.48 | 14.53 | 70.67 |
| base | 128 | 49.97 | 133.28 | 502.41 |
| fold | 128 | 19.81 | 115.17 | 453.85 |
| base | 512 | 200.72 | 533.38 | 2037.23 |
| fold | 512 | 79.48 | 460.23 | 1841.17 |

Run `bash check.sh` here to verify the service records, call counts and
time totals and reproduce the GPU table.

## Numerical checks

Run `bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` from the
repository root to exercise both projection formats against the original
reduction, including shifted addresses and uneven output sizes. The
[full-vocabulary replay](../grant-order/#comparing-native-implementations)
used the control source tree and the installed candidate plan, filtering
the generated requests to step 127. Both outputs for each of 29 prompts
matched across all 248,320 FP32 logits, including the split-versus-full
recomputation check. The [digest](logits.json) matches the earlier build.
This preserves the known differences from Flare.

## Variation in the traced runs

The single traced candidate was slower in elapsed prefill time at all
three lengths despite lower kernel totals. At 512 tokens the device
span rose from 2,356 to 2,770 ms. Idle time rose from 257 to 854 ms.
Of that idle time, 113 and 654 ms respectively immediately preceded
expert uploads. Both captures had 494 such uploads and the same total
host-to-device bytes at that length. The [gap labels](../route-overlap/gaps.sh)
identify adjacent activities only. These traces explain why kernel
time alone cannot predict service latency. The four service processes
above ran separately without tracing.

## Frozen panel and continuation replay

The [installed worker](https://github.com/WarpFoundry/MuxRT/commit/367452aa)
matched uninterrupted generation on IDs and scores at 16, 128, 512, 513 and
1009 tokens. From the decoder panel directory, run
`check-resume.sh HOST DEPLOYMENT --scores` and
`questions/run-q4.sh HOST DEPLOYMENT PANEL` for each frozen panel.
All prompt IDs matched the frozen inputs. All 768 question and answer ID
pairs matched the previous worker. Development scored 245/384 and holdout
248/384. This leaves the [22 common misses](../reference-repeat/) unresolved.
Source verification matched before and after replay, including all nine shards.
