# Grouped expert projections on RTX 5060 Ti

The worker keeps four assignments per group. In each eight-lane reduction,
lanes exchange partial sums with their XOR partners at distances four and
two. Each pair now holds one job. The distance-one step and final two
cross-group additions preserve the original reduction tree. Lanes 0, 2,
4 and 6 store the four results in their original output slots.

The scheduler checks BF16 input and intermediate alignment and row strides
once per wave. Aligned groups read four consecutive BF16 elements directly.
Shifted views use individual jobs with checked loads. Single-token decode,
original shard bytes, scales, activation precision, KV policy, placement,
memory grants and routing order are unchanged.

## GPU captures

Use [q4-speed](../../../../benchmarks/decoder_panel/q4-speed/) with the
4096-byte marker, then run [waves.sh](../exact-products/waves.sh) with
the device JSON and raw worker trace. One capture preceded each worker's
first service run. Summed prefill durations for grouped_wave and
project_wave in milliseconds follow.

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| base | 39.806 | 216.531 | 802.201 |
| eight | 39.783 | 239.913 | 892.667 |
| fold | 39.260 | 206.526 | 755.946 |
| aligned | 36.418 | 164.862 | 554.523 |

Base is cf99bf47. The eight trial shares weights across eight assignments
where possible in a wide batch. At 512 tokens its gate and up projections
took 581 ms versus 485 ms on base. We dropped this variant. Fold changes
the reduction only. Aligned combines fold with wave-level alignment checks.
Recreate either intermediate worker by applying its gzip-compressed patch
to base. All builds use the same [A16 plan](../routed-batches/a16.json).
See [binary hashes](binaries.sha256).

## Client timings

Use the [service procedure](../lookup-tiles/#reproduction). Each fresh
process ran five rounds with two warmups and one measured request per
length per round. Rows follow launch order. Each cell gives median TTFT
in milliseconds and subsequent decode tokens/s over 15 intervals.

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| base1 | 145.98 / 57.39 | 559.14 / 55.82 | 1902.13 / 54.46 |
| eight1 | 146 / 60.9 | 593.19 / 58.38 | 1990.76 / 56.1 |
| fold1 | 165.57 / 61.15 | 552.79 / 55.5 | 1860.43 / 52.05 |
| aligned1 | 144.79 / 53.78 | 691.57 / 47.85 | 2026.81 / 51.06 |
| base2 | 138.33 / 57.86 | 578.52 / 58.63 | 1916.32 / 56.34 |
| aligned2 | 136.83 / 56.65 | 513.09 / 60.52 | 1687.06 / 57.35 |
| aligned3 | 137.09 / 54.02 | 517.5 / 54.21 | 1661.62 / 51.8 |
| base3 | 143.72 / 61.45 | 558.86 / 56.32 | 1907.82 / 55.29 |
| aligned4 | 137.74 / 53.96 | 516.54 / 54.08 | 1662.43 / 52.21 |
| base4 | 236 / 42.7 | 711.34 / 48.93 | 2240.38 / 51.25 |

## Comparing base and aligned

Pair processes by numeric suffix, matching each measured prompt by round,
sample and input IDs. The two intermediate trials are excluded. The
[paired changes](paired.json) are aligned minus base. The pooled columns
use independent medians of all 20 observations per worker and length.

| Tokens | Pooled TTFT ms | Faster requests | Median paired TTFT change ms | Pooled decode tokens/s |
|---|---:|---:|---:|---:|
| 16 | 147.22 → 139.03 | 14/20 | −3.46 | 55.70 → 54.00 |
| 128 | 572.90 → 517.02 | 14/20 | −37.39 | 54.50 → 54.15 |
| 512 | 1954.12 → 1703.28 | 15/20 | −231.81 | 53.44 → 56.26 |

The first process pair regressed at 128 and 512 tokens. The fourth had
an unusually slow control. Both are included. At 512 tokens only 8/20
paired decode intervals improved, despite the higher pooled rate.
This supports a prefill gain on this workload. It does not establish
a decode gain or parity with [Flare](../local-greedy/).

Run `bash check.sh` here to verify all 450 service responses including
warmups, timing summaries and GPU call counts. All IDs and scores matched
the archived control. GPU IDs in client logs are anonymized. Run
`bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` from the
repository root for native cache, scatter and projection checks. The
shifted-input case starts a full wave one BF16 element into its buffer
and checks all 64 scattered rows against individual projections.

Use the [cross-build replay](../grant-order/#comparing-native-implementations)
with the base tree, aligned deployment and requests filtered to step 127.
All 14,402,560 FP32 scores matched for 29 prompts at two output positions
across builds, including split-versus-full recomputation.

The [aligned worker](https://github.com/WarpFoundry/MuxRT/commit/6642b572)
matched uninterrupted IDs and scores at 16, 128, 512, 513 and 1009
tokens. From the decoder panel directory, run
`check-resume.sh HOST DEPLOYMENT --scores` and
`questions/run-q4.sh HOST DEPLOYMENT PANEL` for each frozen panel.
All prompt IDs matched the frozen inputs. All 768 answers matched the
previous worker with 245/384 correct on development and 248/384 on holdout.
The [22 common misses](../reference-repeat/) remain. The source manifest
matched before and after testing, including the nine original shards.
