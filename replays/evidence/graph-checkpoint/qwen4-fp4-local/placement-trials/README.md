# Mixed MoE execution trials on RTX 5060 Ti

These are independent variants of MuxRT `699c538c`, using the same
[AxonMill allocation](../compact-residency/plan.json) and the original nine
shards. The [reference worker](../device-routing/) uses vector projections
and pins the lowest expert IDs. All runs use the same 45 requests over five
rounds. The medians exclude two warmups per length per round. ID and score
checks include warmups. Flare values in the reports are [unmatched
diagnostics](../flare-local/), unsuitable for release decisions.

## Prefill matrix instructions

[The experimental patch](tensor.patch.gz) applies to the base revision.
With `MUXRT_MIXED_MMA=1`, the SM120a build uses native BF16, MXFP8 and
NVFP4 matrix instructions during A4 prefill. Decode retains vector
projections. Run `bash extensions/mixed-moe/check-mma.sh` on that build
tree for the [192 synthetic comparisons](mat-mma.json). The [stream
check](mat-stream.json) passed split and recompute checks within the build.

| Worker | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| [Reference](../device-routing/single-five.json) | 223.40 / 49.34 | 1,105.58 / 49.44 | 4,288.09 / 42.34 |
| [Prefill MMA](mat-five.json) | 231.73 / 50.96 | 1,113.53 / 49.58 | 4,310.18 / 44.85 |

Cells show median time to first token in ms and decode tokens/s over
15 steps. The trial changed 280 of 720 generated IDs and all reported
log probabilities. Different continuations also change the routed workload.
No length improved median TTFT. This variant was dropped without a full
question-panel evaluation. Output divergence alone does not quantify
accuracy loss.

## First-touch placement

[This separate patch](first.patch.gz) reserves the first 159 distinct
experts encountered per layer for the worker lifetime. Within a chunk,
the scheduler visits active expert IDs in ascending order. A shared LRU
still covers 343 slots. The [five-round report](first-five.json) gives
339.12 / 44.34, 1,277.45 / 48.19 and 5,033.26 / 43.22 in the same order.
All 720 IDs and scores matched. Sampled peak process-tree RSS fell from
5,696.32 MiB to 3,875.66 MiB. This measures touched memory for this
sequence of requests, not a lower worst-case allocation. First-token
latency regressed in all three medians. The base policy remains in place.

Use a fresh checkout of the base revision for each patch. Pipe the
decompressed patch to `git apply` at the repository root, then follow the
[build and import steps](../batched-prefill/#reproduction) with the compact
plan. Set `MUXRT_MIXED_MMA=1` only for the tensor patch. Use the same
[service client](../../../benchmarks/decoder_panel/q4-speed/) in
`probe-muxrt 5` mode. The original [input checks](../device-routing/verified.txt)
matched again after each run. Run `bash check.sh` here to reproduce report
and sequence comparisons from the compressed captures.

## Larger prefill grant

[AxonMill fe9f6b6](https://github.com/WarpFoundry/AxonMill/commit/fe9f6b6)
generated the [wide plan](broad-plan.json) with the same compact export
command except for `--chunk 512`. The grant remains 14,848 MiB. The
additional workspace leaves 6,677 expert slots. The worker binary matches
the reference SHA-256. All 720 output IDs and scores matched, including
warmups. No separate question panel was run for this allocation.

| Input | Grants, 24 → 512 | Sum of stream intervals, ms | TTFT, ms | Decode tokens/s |
|---:|---:|---:|---:|---:|
| 16 | 1 → 1 | 223.08 → 214.21 | 214.64 | 50.62 |
| 128 | 6 → 1 | 1,104.64 → 1,072.19 | 1,072.55 | 49.14 |
| 512 | 22 → 1 | 4,282.53 → 4,181.88 | 4,182.40 | 43.95 |

The last two columns use the [wide run](broad-five.json). The 128-token
decode median slipped slightly. These sequential runs do not isolate
the effect of grant size from changes in cache placement or host load.

One additional [instrumented round](broad-traced.jsonl.gz) measured
a [512-token span](broad-device.json) of 4,271 ms. Summed activity times
include 3,646 ms of kernels and 43 ms of host-to-device copies. The
activity union leaves 581 ms idle inside that window. The [kernel
counts and summed durations](broad-kernels.tsv) cover the 512-token
prefill only, in nanoseconds, count and CUDA symbol order. The two
tile projections account for 1,411 ms, routed wave projections 1,257 ms
and causal attention 595 ms. Instrumented timings are diagnostic only.
