# Shared projections and routed groups on RTX 5060 Ti

The native worker keeps the checkpoint's row-major BF16, MXFP8 and
NVFP4 bytes in their original types. The [24-row compact plan](../compact-residency/plan.json)
is unchanged for the first four trials. The last two reuse the same
installed worker binary with different allocations.

* [Channel reuse](https://github.com/WarpFoundry/MuxRT/commit/a985abd8)
  reuses the inputs for four output channels on full eight-row tiles
  when there are at least 512 channels and the width is divisible by
  four. The 128-column FMA chains and warp summation order stay intact.
* [Routed groups](https://github.com/WarpFoundry/MuxRT/commit/67a87e02)
  adds four-way reuse within an A4 wave when consecutive assignments
  name the same resident expert. The cache cannot replace a pending
  slot. Down projections scatter to the original ranks. Remaining jobs
  use the single-assignment reduction.
* [Joint dispatch](https://github.com/WarpFoundry/MuxRT/commit/621f6d8a)
  prepares activations once for projections with a common input and
  dispatches short grants together. The mixer, recurrent projections,
  full attention and shared experts use the same interface. The
  [isolated patch](fan.patch.gz) applies to the channel reuse revision
  to test joint dispatch without routed groups.

## Five service rounds per worker

Cells show median client time to first token in ms and decode tokens/s
over the following 15 steps. Each round includes two warmups per length
and one timed request per length. The Flare service used its signed
sampling, speculation and cache configuration. See [the observed
differences](../flare-local/) before interpreting the numbers. These
separate runs do not satisfy the matched comparison protocol.

| Configuration | 16 input tokens | 128 input tokens | 512 input tokens |
|---|---:|---:|---:|
| [Previous worker](../causal-tiles/causal-five.json) | 190.34 / 47.78 | 1,050.14 / 49.27 | 3,759.78 / 42.59 |
| [Channel reuse](channel-five.json) | 183.64 / 44.83 | 962.83 / 48.66 | 3,392.14 / 40.73 |
| [Add routed groups](route-five.json) | 169.52 / 51.54 | 860.55 / 49.00 | 3,004.73 / 41.60 |
| [Channel reuse and joint dispatch](fan-five.json) | 190.19 / 52.46 | 968.93 / 52.80 | 3,446.44 / 43.92 |
| [All three, 24 rows](joint-five.json) | 170.21 / 56.30 | 871.93 / 52.90 | 2,989.51 / 45.73 |
| [All three, 512 rows](span-five.json) | 167.39 / 54.80 | 828.77 / 58.08 | 2,699.06 / 46.93 |
| [All three, 256 rows](fit-five.json) | 180.38 / 50.88 | 903.22 / 56.82 | 3,132.29 / 45.57 |
| [Flare diagnostic](../flare-local/speed.json) | 91.01 / 61.91 | 207.02 / 58.50 | 286.98 / 63.52 |

The [512-row plan](../placement-trials/broad-plan.json) used 7,383 MiB
of host budget. It had the lowest median TTFT at all three lengths in
these trials. The 24-row plan decoded faster in the short bucket.
The [256-row plan](fit-plan.json) fits a 7,316 MiB host limit, shares
the compact plan's fixed quota and retains 330 replaceable slots.
Hardware load varies between runs. This comparison does not establish
a universal best chunk size.

## Reproduction

Generate the fitted plan from the original shards in
[AxonMill b1fdac6](https://github.com/WarpFoundry/AxonMill/blob/b1fdac6/docs/development.md#fit-a-prefill-grant-to-both-memory-budgets).
For the wide plan, increase the host budget to 11,264 MiB. The target
prompt is 512 in both exports. Use the [native build and import procedure](../batched-prefill/#reproduction)
and the [five-round service probe](../../../benchmarks/decoder_panel/q4-speed/).
Verify the [input hashes](../device-routing/verified.txt) before and after.
Only allocation fields change between plans.

Run `bash extensions/mixed-moe/check-experts.sh "$CHECKPOINT" "$LAYOUT"`
for bitwise channel reuse, joint dispatch and repeated-expert tests.
Run `bash extensions/mixed-moe/check-stream.sh --kv-e4m3 --moe-a4 "$CHECKPOINT" "$LAYOUT"`
for chunk splits and recomputation. All four worker variants reproduced
the archived [expert results](../device-routing/single-experts.json) and
[stream responses](../causal-tiles/causal-stream.json). The service
captures include all 45 requests per configuration. Run `bash check.sh`
here to verify reports, grant counts, input IDs, all 4,320 generated
positions and their scores against the previous worker. The script
also prints median sums of device prefill stream intervals in ms.

## Frozen regression on the 512-row plan

[Both panels](accuracy.json) used the installed span worker. Each raw
response file was byte-identical to the corresponding [previous
worker](../causal-tiles/accuracy.json) response file. The development
and holdout scores were 246/384 and 247/384. Of the items where Flare's
reported raw top choice was correct, MuxRT missed 18 and 19 respectively.
The per-item goal is still open. No separate panel result is claimed
for the other configurations.

Use the [question scripts](../../../benchmarks/decoder_panel/questions/)
to regenerate and compare responses locally. The offline check validates
the worker hash and archived summary against the earlier panel fingerprints.
The original [input hashes](../device-routing/verified.txt) matched again
after the holdout run.
