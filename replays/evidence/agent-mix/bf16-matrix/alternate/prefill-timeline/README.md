# Native BF16 service timeline

RTX 5060 Ti 16 GB, CUDA 13, full reductions and the resident row cache.
The baseline is 5f13325f built with CUTLASS and FlashInfer headers.
Both services use the same four-session limit and original weights. Each
request has consecutive synthetic input IDs starting at one plus its
zero-based row index and generates one token. Times here include JSON
transport and readout. They cannot qualify decode, quality or a comparison
with another engine.

## Separating host and GPU work

Build [kernel_trace.cpp](../../../../../benchmarks/native_stock/kernel_trace.cpp)
as a shared library with the CUDA and CUPTI headers and libcupti.so.13.
Run [prefill_timeline.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/prefill_timeline.py)
with CLI path, checkpoint directory and a fresh output directory.
Repeat with another output directory and `--library /path/to/activity.so`.
Pass the control directory, trace directory and output JSON path to
[check_prefill_timeline.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_prefill_timeline.py).
The two plain checkpoint JSON archives contain its per-trial summaries.
All 72 batch outputs matched their uninstrumented controls.

The table gives medians of six batches in milliseconds. Dispatch is the
largest first-dispatch delay in the uninstrumented batch. GPU time is
the union of recorded kernels. GEMM sums CUTLASS matrix kernel durations.
Copy is the extra GPU coverage of copies and fills. Launch is the union
of host CUDA driver and runtime launch calls across threads. Exposed is
the part of Launch outside all recorded GPU activity. These intervals
overlap and must not be added. Gaps can include synchronization, other
host work, scheduling and client overhead. CUPTI perturbs timing, most
visibly on the shortest Qwen3 case.

| Model | Width × tokens | Control | Dispatch | Traced | GPU | GEMM | Copy | Launch | Exposed | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1x96 | 4.2756 | 0.0041 | 4.8411 | 3.6750 | 2.6858 | 0.0009 | 0.5316 | 0.0248 | 1.1645 |
| Qwen3-0.6B | 1x256 | 7.1317 | 0.0053 | 7.2228 | 6.3858 | 4.9894 | 0.0009 | 0.5170 | 0.0191 | 0.8355 |
| Qwen3-0.6B | 1x512 | 12.8767 | 0.0066 | 12.7676 | 11.9770 | 9.5913 | 0.0011 | 0.5210 | 0.0148 | 0.7896 |
| Qwen3-0.6B | 4x96 | 10.0753 | 0.0106 | 9.8266 | 8.7771 | 7.1171 | 0.0010 | 0.6085 | 0.0196 | 1.0501 |
| Qwen3-0.6B | 4x256 | 25.0970 | 12.3257 | 25.2262 | 23.3980 | 19.1860 | 0.0021 | 1.0451 | 0.0316 | 1.8246 |
| Qwen3-0.6B | 4x512 | 47.0183 | 23.4308 | 47.5990 | 45.5221 | 37.3648 | 0.0024 | 0.9180 | 0.0329 | 2.0749 |
| SmolLM2-1.7B-Instruct | 1x96 | 10.9548 | 0.0072 | 10.7544 | 10.0151 | 8.9454 | 0.0009 | 0.4666 | 0.0103 | 0.7506 |
| SmolLM2-1.7B-Instruct | 1x256 | 20.0168 | 0.0073 | 19.7029 | 18.9942 | 17.1466 | 0.0010 | 0.4980 | 0.0094 | 0.7370 |
| SmolLM2-1.7B-Instruct | 1x512 | 37.6710 | 0.0090 | 37.7511 | 36.9204 | 33.5163 | 0.0011 | 0.4716 | 0.0090 | 0.7969 |
| SmolLM2-1.7B-Instruct | 4x96 | 29.3438 | 0.0163 | 28.7536 | 27.8407 | 25.2657 | 0.0010 | 0.5996 | 0.0120 | 0.9655 |
| SmolLM2-1.7B-Instruct | 4x256 | 74.9953 | 37.3443 | 75.0857 | 73.4535 | 67.1313 | 0.0021 | 1.0088 | 0.0155 | 1.6744 |
| SmolLM2-1.7B-Instruct | 4x512 | 145.1192 | 72.3638 | 146.0116 | 143.7834 | 130.0521 | 0.0024 | 0.8696 | 0.0212 | 2.3776 |

## Pair or four-way opening

Repeat the control with the original installed descriptors and a separate
installation setting `bf16_opening_limit` to 512 on both plugins. Use the
order pair, four, four, pair. The four suffixes on the client JSON files
are pair, four, four2 and pair2. All corresponding token IDs matched.
These are the median first and last reply times in ms for four simultaneous
requests across 12 trials per mode. The workspace remained at 2048 rows.

| Model | Tokens per row | Pair first | Pair last | Four first | Four last |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 256 | 12.63 | 24.87 | 23.64 | 23.65 |
| Qwen3-0.6B | 512 | 23.94 | 47.39 | 46.83 | 46.84 |
| SmolLM2-1.7B-Instruct | 256 | 37.57 | 74.89 | 72.32 | 72.33 |
| SmolLM2-1.7B-Instruct | 512 | 72.78 | 145.67 | 145.92 | 145.92 |

The second pair waited while the GPU served the first. Combining all
four delayed the earliest reply substantially. Keep the current default.

## Short projection candidate

The backend in 9f305bfc replaces one candidate in the short BF16 plan.
It changes warp width and pipeline depth for eligible projections with
65–96, 129–160 and 193–224 rows. The other tested lengths are controls.
The backend still compares each eligible candidate against the active
cuBLAS reference before using it and chooses by measured device time.
[Exhaustive width checks](exact.txt) against the full-reduction path cover
21,627 products across nine geometries and three seeds.

Use the same binaries with their corresponding workers in separate
installations. The tables below use median client milliseconds and
100 × (1 − candidate / baseline). Positive values indicate shorter time.
They compare MuxRT versions only.

### One resident worker at a time

Run the control with `--tiles` in baseline, candidate, candidate,
baseline order for each checkpoint. Each of the four reports in the
tiles archive contains 20 observations per length after four warm rounds.
All corresponding tokens matched. The pooled reduction uses 40 observations
per version. The last two columns use just the first two or last two runs.

| Model | Rows | Baseline | Candidate | Pooled | Baseline first | Candidate first |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 72 | 4.057 | 3.986 | +1.75% | +4.35% | -2.48% |
| Qwen3-0.6B | 96 | 4.256 | 4.120 | +3.19% | +11.09% | -2.43% |
| Qwen3-0.6B | 128 | 4.426 | 4.421 | +0.13% | +7.38% | -3.43% |
| Qwen3-0.6B | 160 | 5.914 | 5.664 | +4.24% | +8.87% | -1.13% |
| Qwen3-0.6B | 192 | 6.069 | 6.033 | +0.59% | +5.82% | -1.56% |
| Qwen3-0.6B | 224 | 7.034 | 6.768 | +3.78% | +7.31% | +0.19% |
| Qwen3-0.6B | 256 | 7.011 | 7.058 | -0.66% | +3.44% | -4.45% |
| SmolLM2-1.7B-Instruct | 72 | 10.560 | 10.591 | -0.29% | -0.95% | +1.32% |
| SmolLM2-1.7B-Instruct | 96 | 10.773 | 10.763 | +0.09% | -1.77% | +1.85% |
| SmolLM2-1.7B-Instruct | 128 | 11.289 | 11.172 | +1.04% | +1.87% | +0.59% |
| SmolLM2-1.7B-Instruct | 160 | 14.441 | 14.159 | +1.95% | +3.82% | +0.58% |
| SmolLM2-1.7B-Instruct | 192 | 15.441 | 15.344 | +0.63% | +0.83% | +0.56% |
| SmolLM2-1.7B-Instruct | 224 | 19.368 | 18.931 | +2.25% | +3.46% | +1.39% |
| SmolLM2-1.7B-Instruct | 256 | 19.798 | 19.798 | -0.00% | +0.24% | -0.11% |

### Alternating calls

Run [paired_prefill.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/paired_prefill.py)
with baseline CLI, candidate CLI, checkpoint directory and output JSON path.
Both services remain resident. Only one request is active at a time.
Each pair alternates the first worker, giving 20 calls per order and length.
All 560 measured pairs returned equal token IDs. This test requires both
grants to fit. Its context switching and memory conditions differ from
the single-worker test.

| Model | Rows | Baseline | Candidate | Pooled | Baseline first | Candidate first |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 72 | 4.172 | 4.145 | +0.64% | -0.43% | +2.95% |
| Qwen3-0.6B | 96 | 4.357 | 4.250 | +2.47% | +3.82% | +2.01% |
| Qwen3-0.6B | 128 | 4.571 | 4.661 | -1.96% | -3.00% | +0.41% |
| Qwen3-0.6B | 160 | 6.135 | 5.821 | +5.12% | +5.04% | +5.25% |
| Qwen3-0.6B | 192 | 6.315 | 6.250 | +1.04% | +2.33% | +0.65% |
| Qwen3-0.6B | 224 | 7.222 | 7.006 | +2.99% | +4.25% | +1.49% |
| Qwen3-0.6B | 256 | 7.145 | 7.223 | -1.08% | -2.37% | -0.10% |
| SmolLM2-1.7B-Instruct | 72 | 10.749 | 10.614 | +1.25% | +0.14% | +2.04% |
| SmolLM2-1.7B-Instruct | 96 | 10.912 | 10.865 | +0.44% | -0.04% | +0.92% |
| SmolLM2-1.7B-Instruct | 128 | 11.217 | 11.092 | +1.12% | +2.07% | -0.38% |
| SmolLM2-1.7B-Instruct | 160 | 14.707 | 14.340 | +2.49% | +2.49% | +2.40% |
| SmolLM2-1.7B-Instruct | 192 | 15.469 | 15.688 | -1.42% | -2.13% | -0.30% |
| SmolLM2-1.7B-Instruct | 224 | 19.604 | 19.063 | +2.76% | +2.91% | +2.26% |
| SmolLM2-1.7B-Instruct | 256 | 19.992 | 19.968 | +0.12% | -0.91% | +1.27% |

At 160 and 224 rows both models improved in both alternating orders.
Separate process runs varied more, including a reversal on Qwen3 at 160.
Control lengths also shifted. The small changes at 72 and 96 are
inconclusive. These synthetic first-token measurements do not establish
a gain on a prompt corpus or meet the external engine performance gate.
