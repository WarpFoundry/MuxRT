# Exact paired NVFP4 scaling for grouped projections

At 512 tokens the grouped worker reduced median time to first token
(TTFT) by 8.33 ms. Nine of ten matching requests improved. Decode
throughput varied in both directions. This comparison covers MuxRT
builds only. The [Flare accuracy gap](../gb206-replay/) remains open.

## Service results

Base / grouped medians across ten measured requests per length. Pairs
match process order within each build, round and sample. Paired change
is the median of the individual TTFT differences, grouped minus base.

| Tokens | Device prefill ms | TTFT ms | Decode tokens/s | Faster TTFT | Paired change ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 66.12 / 65.50 | 66.57 / 65.98 | 63.43 / 66.79 | 6/10 | −1.03 |
| 128 | 283.04 / 276.14 | 283.48 / 276.57 | 66.38 / 60.75 | 6/10 | −1.17 |
| 512 | 958.60 / 949.70 | 959.21 / 950.88 | 64.20 / 63.29 | 9/10 | −10.26 |

Median I/O stall at 512 tokens ranged from 74.17 to 75.21 ms in
these four processes. Decode did not use the grouped path. At 128
tokens the measured service rate fell 8.5% despite nearly identical
expert kernel times. The runs cannot establish why.

## Why the change is limited to grouped work

One trace per worker on RTX 5060 Ti. Each cell shows total time in
`grouped_wave`, `project_wave` and `swiglu` during prefill / decode
in ms. Decode covers 15 intervals. The grouped build changes only
the aligned reader used by grouped projections.

| Tokens | Base | Candidate (all vector reads) | Grouped |
|---:|---:|---:|---:|
| 16 | 21.44 / 48.96 | 21.13 / 51.04 | 21.13 / 48.91 |
| 128 | 106.71 / 49.06 | 104.68 / 51.12 | 104.67 / 48.97 |
| 512 | 399.16 / 49.11 | 390.86 / 51.24 | 390.87 / 49.02 |

[Candidate](candidate.patch.gz) widened after scaling on the single-job
path too. That added about 2 ms to decode kernel time at every length.
In the [first crossover](service.json), 512-token TTFT improved in nine
pairs but 128-token TTFT improved in only four. The 16-token median
I/O stall varied from 3 to 129 ms across processes. These service
measurements cannot isolate small changes in GPU time.

## Reproduction

Use 5d640000 for base, that revision with the compressed patch for
candidate, and the grouped implementation in this commit. The
[preload plan](../dynamic-preload/preload.json) and plugin descriptor are
identical. No checkpoint, scale, precision policy or reduction order
changes. The exact block product fits in FP16, including the smallest
nonzero magnitude of 2⁻¹⁰. Each pair is widened to FP32 before accumulation.
The native expert test compares all 16 codes times 254 finite scales in
four positions for both vector paths, including signed zeros.

Follow the [service protocol](../preloaded-pairs/) using process order
candidate1, base1, base2, candidate2, then grouped1, base3, base4,
grouped2. Each process runs five rounds with two warmups for every
length. Trace each build separately with the same CUPTI collector.
Run `bash check.sh` to verify the recorded prompts, IDs, token scores,
kernel totals, service medians, memory pressure, scored resume and
frozen answers. GPU IDs are normalized.

All 360 service requests and 27 traced requests matched the frozen
token IDs and scores. Scored resume matched uninterrupted generation at
16, 128, 512, 513 and 1,009 tokens. The grouped build reproduced all
768 previous MuxRT answers (245/384 development and 248/384 holdout).
The original input manifest passed before and after the tests. No
independent Flare runs were added to this comparison.
