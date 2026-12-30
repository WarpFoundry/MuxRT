# Exact NVFP4 block products

The vector reader multiplies E2M1 codes by E4M3 block scales. The product
has at most six significant binary digits. Its nonzero magnitude ranges
from 2⁻¹⁰ to 2,688, entirely within the normal range of BF16. Rounding it
to BF16 and expanding it to FP32 therefore preserves the bits. The reader
now uses the product directly. Global gains, input rounding, accumulation
and raw weight formats are unchanged.

Run `bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` from the
repository root. A CUDA test compares all 16 codes times 254 finite scale
encodings in all four vector positions to the scalar BF16 implementation.
It checks both signs of zero. Projection tests also cover mixed nibbles,
misaligned buffers and short reductions.

## Measurements on RTX 5060 Ti

Run the [service procedure](../lookup-tiles/#reproduction) with the
[A16 plan](../routed-batches/a16.json), base 23139ce6 and the recorded
[binaries](binaries.sha256). Each row is a fresh process with five rounds,
two warmups per length per round and one measured request at each length.
Each cell shows median client TTFT in ms and decode tokens/s over the
next 15 intervals. All 180 responses matched saved IDs and scores.

| Process in order | 16 | 128 | 512 |
|---|---:|---:|---:|
| base1 | 144.50 / 52.78 | 680.36 / 49.25 | 2350.12 / 41.69 |
| exact1 | 252.13 / 43.62 | 666.52 / 44.01 | 2419.32 / 39.05 |
| exact2 | 140.19 / 60.54 | 573.42 / 56.04 | 2001.64 / 47.73 |
| base2 | 159.61 / 49.56 | 607.42 / 52.34 | 2063.41 / 45.65 |

The two pairs disagree at 16 and 512 tokens. There is no consistent
service speedup. In separate [CUPTI captures](../../../../benchmarks/decoder_panel/q4-speed/)
the routed projection kernels took less time in both phases at every
length. One trace per worker limits precision.

| Tokens | Prefill ms, base → exact | 15 decode steps ms, base → exact |
|---|---:|---:|
| 16 | 40.678 → 39.797 | 48.954 → 47.651 |
| 128 | 219.693 → 216.391 | 48.961 → 47.638 |
| 512 | 810.172 → 799.691 | 48.972 → 47.651 |

Run each capture before that worker's first service run. Use the 4096-byte
marker and `bash waves.sh DEVICE.json WORKER.tsv` to group the trace by
length, phase and symbol, with call count and duration in ns. GPU IDs
in logs are anonymized. Run `bash check.sh` here to verify summaries,
call counts and replies. It prints routed projection and attention
times in ms. See the attention comparison below.

## Parallel causal scores

The second comparison uses [exact](https://github.com/WarpFoundry/MuxRT/commit/82416847)
as its control. Each of eight warps computes one score for a different
history position. Within each score it reduces eight groups of 32 columns
and adds their totals in the original order. The block shares eight FP32
scores and updates the online softmax and value accumulator in causal
order. A short tail uses the previous reduction. Each query sees only
its own prefix, including within a multi-row grant. No KV bytes or
persistent workspace are added.

Use the same procedure as above with the parallel worker. The separate
parallel GPU trace ran before parallel1. Both exact and parallel used the
same checkpoint and plan. All 180 additional responses, including warmups,
matched the archived IDs and log probabilities.

| Process in order | 16 | 128 | 512 |
|---|---:|---:|---:|
| parallel1 | 139.91 / 61.27 | 574.31 / 58.83 | 1926.62 / 56.14 |
| exact3 | 142.10 / 60.29 | 585.32 / 56.58 | 1995.98 / 47.59 |
| exact4 | 140.03 / 58.28 | 568.64 / 58.02 | 2009.11 / 48.68 |
| parallel2 | 141.24 / 58.57 | 559.57 / 60.87 | 1913.27 / 59.20 |

At 512 tokens, median TTFT fell by 3.5% and 4.8% and median decode
throughput rose by 18.0% and 21.6%. The 16-token TTFT medians moved in
opposite directions. Neither pair establishes parity with the independent
[Flare reference](../local-greedy/), which used different timing boundaries.

Summed durations of the attention kernels in each capture, in ms:

| Tokens | Prefill, exact → parallel | 15 decode steps, exact → parallel |
|---|---:|---:|
| 16 | 0.152 → 0.099 | 2.885 → 1.056 |
| 128 | 8.445 → 2.855 | 15.967 → 3.947 |
| 512 | 133.157 → 41.796 | 60.799 → 13.840 |

Run `bash extensions/mixed-moe/check-kv.sh` from the repository root.
The CUDA test retains the original serial kernel as an independent
reference. It compares packed and expanded KV reads, causal grants of
one to eight queries and every tail length at 2,041–2,048 positions.

The [cross-build replay](../grant-order/#comparing-native-implementations)
compared 23139ce6 with the combined product and attention changes. Use
the parallel plan and filter the request generator to step 127. All
14,402,560 raw FP32 logits matched for 29 prompts at two output positions
across both builds, including the split-versus-full recomputation check.

The [combined worker](https://github.com/WarpFoundry/MuxRT/commit/d7590e98)
reproduced uninterrupted IDs and scores at 16, 128, 512, 513 and 1009
tokens. From the decoder panel directory, run
`check-resume.sh HOST DEPLOYMENT --scores` and
`questions/run-q4.sh HOST DEPLOYMENT PANEL` for each frozen panel.
Every input matched the frozen IDs. All 768 answers reproduced the
previous worker, scoring 245/384 on development and 248/384 on holdout.
The [22 common misses](../reference-repeat/) remain. The source manifest
matched before and after testing, including all nine weight shards.
