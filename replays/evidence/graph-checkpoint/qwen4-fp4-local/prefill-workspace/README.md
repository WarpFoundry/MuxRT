# Reuse prefill memory across the layer

The decoder uses up to 512 prompt rows in one span on the original Qwen4
FP4-Local input-cache plan. The previous limit was 128. This applies to
the native mixed MoE worker. No new weights, graph artifact, device
allocation or plan fields are needed. The same hardware pool reported a
high-water mark of 14,892,503,200 bytes for both native captures.

## Storage lifetime

Before routing, two buffers are idle. Each token has 16,384 floats for
eight routed outputs and 2,048 for the merged update. The first buffer
holds two projection banks. The second holds the mixed input, value
projection or recurrent rates and four injection gains. Stream order
makes the following aliases safe.

* The mixer needs only 256 down channels, leaving space for a narrow
  BF16 activation and the normalized residual in the first bank.
* The linear layer casts QKV before convolution reuses its storage.
  Its recurrent context follows the convolution output. Full attention
  needs the original query projection longer, so it writes context
  into space after the key projection in the second bank.
* Input rounding finishes before the query rotation or convolution
  consumes the temporary space. Attention finishes before output
  rounding reclaims it. The final projection can reuse the first bank.
* Routing overwrites both borrowed buffers only after every span has
  completed its mix. The vocabulary projection runs after the last
  expert reduction.

The [native tests](../../../../../extensions/mixed-moe/check-kv.cu)
check the bounds and intersections of simultaneously live views for
every grant from 1 to 512. They compare tiled and serial recurrent
state including 128, 256 and 512 rows. The [expert checks](check.log)
also cover the enlarged projection grid. The full-logit probe matched
all 1,080 rows and 38 separate requests matched the
[terminal and continuation control](../terminal-queries/).

## Native GPU activity

One CUPTI capture per build on the RTX 5060 Ti used the same
[90-request schedule](../restore-counts/). Native winning IDs, scores,
cache hits and restore counts matched the previous control. The following
medians are from five changing prompts per length. The window starts
before the native session reset and ends at the first full-vocabulary
device-to-host readout. It includes host gaps and instrumentation.

| Tokens | Launches | Window ms | Kernel union ms | Memory outside kernels ms | No recorded activity ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 2194 / 2194 | 61.77 / 59.07 | 29.49 / 29.41 | 20.85 / 19.35 | 11.43 / 10.36 |
| 128 | 1843 / 1843 | 204.67 / 201.12 | 144.04 / 143.64 | 38.25 / 36.34 | 22.09 / 21.69 |
| 512 | 6814 / 3481 | 626.72 / 609.39 | 571.05 / 555.48 | 33.74 / 32.43 | 23.08 / 21.17 |

The 512-token projection sums fell from 212.34 to 205.56 ms for MXFP8
and from 81.63 to 73.55 ms for BF16. Routed projections and reductions
took 196.65 / 197.37 ms. Reducing launch count alone cannot close the
remaining performance gap. Changes to the two shorter windows cannot
be attributed to a reduction in launches.

## Installed service without tracing

The same client and host ran 0099d088, e123b824, e123b824, 0099d088 in
fresh processes. Two warmups and one changing sample per length per
round, five rounds per process, greedy generation of 16 tokens. All 180
requests matched the archived prompts, 2,880 output IDs and log
probabilities. All four processes reported zero swap. The original
nine shards passed the identity check before and after testing.

| Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Lower TTFT |
|---:|---:|---:|---:|---:|
| 16 | 60.07 / 55.94 | 60.41 / 56.42 | 68.47 / 68.39 | 5/10 |
| 128 | 208.85 / 204.47 | 209.28 / 204.94 | 69.31 / 70.30 | 7/10 |
| 512 | 628.72 / 610.09 | 629.33 / 610.64 | 68.19 / 68.34 | 10/10 |

The pooled 512-token TTFT median fell 2.97%. The median within-pair
change was −17.43 ms. At 16 tokens the direction reversed in the second
pair, the median paired difference was +0.38 ms and pooled decode fell
slightly. Treat the short-input difference as inconclusive. These results
compare MuxRT builds only. Accuracy and the Flare comparison remain open.

## Reproduction

Run `bash check.sh` here to check the archived activity summaries,
source hashes, four service logs and the paired report. The synthetic
interval test checks overlaps and rejects missing and out-of-order
readouts. Public service logs use zeroed GPU identifiers.

Use a full checkout with CUDA_HOME, CUPTI_ROOT (CUDA 13 include and lib),
nlohmann/json headers and the original checkpoint. Run separately on one
idle GPU. The native script rebuilds the stream probe with an additional
monotonic request timestamp. Raw activities and logits are temporary.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash trace.sh "$MODEL" "$LAYOUT" "$QUESTIONS"
bash replay.sh "$MODEL"
bash ../../../../../extensions/mixed-moe/check-kv.sh
bash ../../../../../extensions/mixed-moe/check-experts.sh "$MODEL" "$LAYOUT"
```

Each row of baseline.txt and wide.txt records the zero-based request
index, input length, launch count, expert-sized uploads, downloads,
window duration, kernel union, memory union, overlap and six sums by
kernel name (MXFP8, BF16, routed projections and reductions, convolution
and recurrence, attention and rotation, other). Times are in nanoseconds.
Memory includes copies and sets. The summaries use independent medians
in milliseconds. Only the two unions and their intersection determine
idle time. The six sums can include overlapping execution.

## Where to spend the next prefill optimization effort

On the five changing 512-token prompts, neither projection family alone
accounts for the gap to the [historical Flare window](../gb206-replay/device/prefill.json).
Use both dense and routed batches for the next engine experiment.
Preserve the short-input and decode paths. Require independent numerical
checks before adopting a new arithmetic order.

| Tokens | Historical Flare ms | Native window ms | Remove dense | Remove routed | Both 3× faster | Both 4× faster |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 98.394 | 59.068 | 43.735 | 47.478 | 41.119 | 38.876 |
| 128 | 160.443 | 201.122 | 126.935 | 145.973 | 114.898 | 104.120 |
| 512 | 276.135 | 609.393 | 330.252 | 411.730 | 291.524 | 251.790 |

Only the first two timing columns are observations, taken in different
runs. The [scenario calculation](budget.jq) subtracts the sum of selected
kernel durations from each native window, then adds back those durations
divided by the hypothetical speedup. Dense includes MXFP8 activation work
and BF16 projections. Routed includes reduction. The table gives medians
after subtraction. Kernel overlap and newly exposed copies can reduce the
savings. The model holds all other costs fixed.

[Per-request factors](budget.json) give the common speedup needed to
reach the historical window under these assumptions, rounded up to
hundredths. A value of 1 means the window already fits and null means
no finite factor suffices. Use this for planning only. Release requires
fresh matched device, client and accuracy measurements.
