# Choosing the projection block size from the input layout

For a complete eight-token tile, each eligible MXFP8 block computes
four output channels with 64 threads. A thread loads two adjacent
E4M3 values, their shared block scale and pairs of rounded activations.
It retains both column accumulators. The 128 original FMA chains and
their reduction tree are unchanged. Inside each half warp the reduction
uses distances 8, 4, 2 and 1 before the two adjacent column sums meet.

The scheduler requires complete 32-column scale groups, two-byte weight
alignment and eight-byte activation alignment. If any wide target in a
joint launch fails these checks, the whole wide launch uses the previous
128-thread implementation. Narrow targets, BF16, partial tiles and
single-token decode keep their existing paths. No weights, scales,
activation formats, KV policy or persistent buffers change.

## GPU measurements

Use the [A16 plan](../routed-batches/a16.json) and the original nine
shards on one RTX 5060 Ti. Control revision 1f7adae6 and all three
candidates used the same [client and plugin metadata](binaries.sha256).
For each worker, one [CUPTI capture](../../../../benchmarks/decoder_panel/q4-speed/)
preceded the first service run. Use the 4096-byte output marker, then
run [waves.sh](../exact-products/waves.sh) with the device JSON and
raw worker trace. GPU identifiers in client logs are anonymized.

Summed wide MXFP8 projection duration during prefill in ms:

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| base | 14.497 | 114.784 | 459.214 |
| pair | 16.124 | 127.143 | 509.055 |
| full | 13.434 | 105.712 | 422.684 |
| dispatch | 12.091 | 95.125 | 380.613 |

Pair uses two channels per half-block, duplicating some activation
loads. Full reuses the same activations across four channels with
64 threads and checks weight alignment inside the device loop.
Dispatch checks the layout before launch. To reproduce either
intermediate experiment, decompress its patch and apply it to base.

## Service runs

Follow the [service procedure](../lookup-tiles/#reproduction) with this
plan. Each row is a fresh process with five rounds. Each round includes
two warmups and one timed request per length. Cells show median client
TTFT in ms and decode tokens/s over the following 15 intervals.

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| base1 | 138.01 / 56.27 | 515.2 / 56.43 | 1671.83 / 59.26 |
| pair1 | 139.64 / 61.4 | 526.33 / 57.23 | 1716.32 / 59.31 |
| full1 | 141.34 / 60.7 | 516.47 / 61.01 | 1640.48 / 59.27 |
| dispatch1 | 135.4 / 58.6 | 497 / 60.79 | 1596.08 / 57.31 |
| base2 | 137.46 / 56.33 | 513.61 / 56.49 | 1670.45 / 57.68 |
| dispatch2 | 144.29 / 60.16 | 526.12 / 60.14 | 1607.49 / 57.15 |
| dispatch3 | 164.19 / 55.93 | 509.19 / 55.47 | 1665.03 / 56.41 |
| base3 | 135.77 / 58.46 | 513.83 / 58.72 | 1666.53 / 57.88 |
| dispatch4 | 195.9 / 61.24 | 523.9 / 55.69 | 1662.82 / 56.5 |
| base4 | 241.82 / 56.24 | 679.13 / 53.63 | 2005.16 / 50.25 |

All 450 replies including warmups matched the archived greedy IDs and
scores. For the final comparison, match base and dispatch processes by
numeric suffix, then match rounds, sample IDs and prompt IDs. Exclude
the two intermediate variants. The [paired differences](paired.json)
are dispatch minus base. Pooled values use 20 individual observations
per length and worker, including the slow fourth control.

| Tokens | Pooled TTFT ms | Faster TTFT | Median paired change ms | Pooled decode tokens/s |
|---|---:|---:|---:|---:|
| 16 | 139.47 → 147.21 | 12/20 | −1.68 | 56.30 → 59.38 |
| 128 | 515.19 → 507.91 | 13/20 | −10.85 | 56.70 → 58.29 |
| 512 | 1688.80 → 1631.39 | 18/20 | −79.36 | 57.10 → 56.55 |

The 512-token TTFT median improved in all four process pairs, by only
1.5 ms in the third. The pooled short-prompt median increased despite
a small majority of faster pairs. At 512 tokens just 4/20 decode
intervals improved. The data support a long-prompt prefill improvement.
Decode parity and the [independent Flare gate](../local-greedy/) remain open.

## Reproduction checks

Run `bash check.sh` here for the archived responses, timing summaries
and kernel counts. It prints wide MXFP8 and total BF16 tile durations
in ms. Run `bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` from
the repository root to compare the paired path with scalar calculations.
The test also checks shifted activations and weights, including a joint
projection whose final target is misaligned by one byte.

The [cross-build replay](../grant-order/#comparing-native-implementations)
used the base tree, dispatch deployment and generated requests filtered
to step 127. All 14,402,560 raw FP32 scores matched across builds for
29 prompts at two positions, including split-versus-full recomputation.

The [dispatch worker](https://github.com/WarpFoundry/MuxRT/commit/abe46f32)
matched uninterrupted IDs and scores at 16, 128, 512, 513 and 1009
tokens. From the decoder panel directory, run
`check-resume.sh HOST DEPLOYMENT --scores` and
`questions/run-q4.sh HOST DEPLOYMENT PANEL` for each frozen panel.
All input IDs matched the panel data. All 768 answers reproduced the
control, with 245/384 correct on development and 248/384 on holdout.
The [22 common misses](../reference-repeat/) remain. The source manifest
matched before and after testing, including the nine original shards.
