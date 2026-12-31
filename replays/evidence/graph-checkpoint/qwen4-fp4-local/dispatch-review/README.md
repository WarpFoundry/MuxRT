# Long prefill dispatch on GB206

The experimental matrix path kept its original dispatch. Across seven isolated candidates, none improved more than three of the five measured 512-token requests. All 360 native requests, including warmups, reproduced the archived token IDs, winning scores and cache counters. These single-process screens include concurrent compiler activity on the host. They cannot establish a small speed difference or service parity.

## Timing screen

Each row is one fresh process in launch order. Times are median native first steps in ms, including readout. The last column compares the same five prompts against base1. Each trial applies only the named patch to b1878447. The two upload trials run permanent GPU hits before waiting for the queued expert uploads. They differ in how much work is eligible per wait.

| Run | Patch | Change | 16 | 128 | 512 | Faster at 512 |
|---|---|---|---:|---:|---:|---:|
| base1 | – | Control | 40.27 | 134.16 | 274.23 | – |
| opt1 | trial | One group of permanent hits | 38.34 | 134.29 | 271.88 | 3 |
| multi1 | multi | Up to six groups | 38.16 | 134.32 | 272.25 | 2 |
| compact1 | compact | One descriptor per tile | 38.37 | 135.83 | 281.23 | 0 |
| mx1 | mx | Wider MXFP8 rectangle | 39.92 | 135.87 | 272.49 | 2 |
| attn1 | causal | Read four adjacent values together | 39.83 | 136.38 | 270.46 | 3 |
| tile1 | static | Specialize by job count | 38.29 | 141.63 | 318.00 | 0 |
| full1 | full | Compute padded fragments | 38.21 | 133.15 | 273.04 | 2 |

## Activity

The control trace uses the first five 512-token prompts in the speed stream, each requesting one token. The last four requests are delimited by successive full vocabulary downloads. In order, the checker prints request index and total GPU milliseconds for routed gate/up, routed down, MXFP8 grids, causal attention and recurrent update. The two routed projections together took 115.2–116.5 ms. Selecting a different path inside the kernel for each tile size increased elapsed time despite the smaller register count for gate/up.

## Partition sums

The [placement test](../route-boundaries/) compared BF16 sums within each half of the expert list. The partial patch tests the effect of that boundary in MuxRT. It groups by expert ID below or above 127, accumulates rounded weighted products in rank order within each half, rounds both sums to BF16 and rounds their sum to BF16. Only the transient normalized coefficient uses its sign bit as the partition tag. The magnitude is restored before multiplication. No stored scale, weight or type changes. The experiment does not claim to reproduce the entire Flare graph.

Reject the extra rounding boundary. On all 384 development questions it gained 15 and lost 23 against the existing matrix path, dropping from 249 to 241 correct. Misses against the first and second independent Flare passes rose from 14 and 10 to 23 and 21. The number missed despite both passes being correct rose from six to 16. The holdout was excluded.

## Reproduction

Use the original nine shards, frozen development panel and pinned plan. From this directory run `bash check.sh` to recompute the comparisons. For a new run, export a clean tree at b1878447 and apply one patch at a time from inside extensions/mixed-moe with `gzip -dc "$patch" | patch -p1`. Follow the [native compilation and input preparation](../../../../../extensions/mixed-moe/check-matrix.sh) with CUDA 13 on SM 120a. Use the speed input for timing and the development input for partial. The original input hashes are in [inputs.sha256](../joint-tiles/inputs.sha256). For the control trace use the [CUPTI tracer](../../../../benchmarks/decoder_panel/q4-speed/) with memory tracing enabled and sort records numerically by start timestamp.
