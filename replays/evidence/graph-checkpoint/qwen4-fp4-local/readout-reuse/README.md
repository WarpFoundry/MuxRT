# Reusing the output buffer during expert dispatch

The last vocabulary projection runs after all routed layers on the same
CUDA stream. During dense prefill, the scheduler lends its 248,320-float
buffer to the gate and up projections. For 224 assignments at width 512
they need 229,376 floats. The idle activation rounding workspace holds
114,688 BF16 intermediate elements out of 131,072 available. The worker
allocates no additional device buffers and does not change the plan.

This path requires unrounded activations, enough readout and intermediate
space, at least 224 replaceable cache slots and the existing density
threshold. Smaller caches still use the 64-job prefill path. Short or
A4 batches use up to 16 jobs. The scheduler keeps the existing flush
before possible slot reuse. No job outlives its expert's residency.
The launch argument limit also bounds the assignment count. At 224
jobs the descriptor array fits below 32,000 bytes and every boundary
fits in an unsigned byte.

## GPU activity

One separate CUPTI trace per build on the RTX 5060 Ti. Each cell shows
base / candidate. The expert subtotal sums grouped_wave, project_wave
and swiglu including shared activations. Idle time includes gaps
between activities in the traced window.

| Input | All prefill launches | Expert subtotal (ms) | All kernels (ms) | Idle (ms) | Traced span (ms) |
|---:|---:|---:|---:|---:|---:|
| 16 | 2,194 / 2,194 | 28 / 24 | 50 / 46 | 64 / 71 | 121 / 124 |
| 128 | 3,130 / 1,843 | 138 / 116 | 256 / 234 | 133 / 260 | 402 / 510 |
| 512 | 12,091 / 6,826 | 502 / 423 | 1,000 / 918 | 245 / 639 | 1,267 / 1,583 |

At 512 tokens the 39 full expert layers launched 741 batches instead of
2,496. Each batch uses two projections and one activation launch. The
final layer still processes one routed row. The two builds transferred
the same number of host-to-device bytes at each length. The traced
spans increased at every length. The untraced client results below
are a separate measurement. The 16-token path never selected the
larger batch, so its timing difference cannot establish a batching gain.

## Untraced service results

The table pools 20 measured observations per length per build.
The last two columns use [matched round and sample IDs](paired.json).
The median of the differences can differ from the difference of medians.

| Input | Base / candidate TTFT (ms) | Base / candidate decode (tokens/s) | TTFT wins | Median paired TTFT change (ms) |
|---:|---:|---:|---:|---:|
| 16 | 128.11 / 116.51 | 58.04 / 56.74 | 12/20 | −3.78 |
| 128 | 388.55 / 378.08 | 57.74 / 59.85 | 15/20 | −22.03 |
| 512 | 1,213.86 / 1,126.66 | 58.01 / 58.69 | 17/20 | −61.50 |

At 512 tokens the first three process pairs favored the candidate.
The fourth regressed from 1,189 to 1,353 ms. Base2 and slab4 both had
elevated latency and remain in the results. Short-input decode declined
in the pooled comparison. The measurements support larger prefill batches
on this device but do not establish a decode gain or independent parity.
All 360 service requests retained the original IDs and scores.

## Reproduction

Use the [same A16 plan](../routed-batches/a16.json) and original nine
shards. Follow the [client procedure](../dense-pairs/) with base
0432613f and candidate 1fc5246c. Run probe-muxrt 5 in the order base1,
slab1, slab2, base2, slab3, base3, base4, slab4. Each round includes
two warmups and one measurement per length. Each request generates
16 tokens at concurrency one. The question panels and scored resume
test ran between pairs two and three. GPU identifiers are normalized.

Run `bash check.sh` here to verify IDs and scores, trace totals,
timings, scored continuation and both 384-question panels. The
[native expert test](../../../../../extensions/mixed-moe/check-experts.cu)
compares single jobs with batches of 1, 63, 65, 223 and 224, checks
unwritten slots and guard words and rejects a one-float short buffer.
All 768 answers matched the prior worker. The [Flare comparison](../gb206-replay/)
still has 20 missed questions correct in both independent passes.
