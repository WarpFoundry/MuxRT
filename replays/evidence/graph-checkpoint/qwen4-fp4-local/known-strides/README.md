# Known projection strides on RTX 5060 Ti

The native prefill dispatcher can give the compiler a constant column
count for aligned BF16 and MXFP8 grids. Independent output projections
use 16 input rows per block for strides 256 (BF16 mixer) or 4096
(MXFP8 attention). Shared-input launches retain eight rows per block
at stride 2048 and for the BF16 stride 8192. Each block still computes
four channels. Stride selection is based on tensor dimensions and
alignment. It requires no input repacking, new buffers or plan changes.

The inner loop issues two iterations per unrolled group. Each lane still
updates its two separate accumulators with a 128-column stride in the
original order. The reduction tree and E8M0 scaling are unchanged.
Other shapes, short tails and mixed alignment keep the generic dispatch.
Single-token decode uses the previous code path.

## Service measurements

One Qwen4 FP4 checkpoint, the [input cache plan](../input-cache/inputs.json)
and native SM120a builds. Compare control 5ada3d80 with the fixed-stride
worker. Each process made five rounds with two warmups and a measured
request per length per round. Each cell shows control / fixed medians
over ten measured requests per build. Decode covers 15 intervals after
the first token. Matched requests have the same sample and round IDs.

The first series used the previous 20 GiB memory ceiling and 512 MiB
swap allowance. The base1 scope reached 512 MiB in swap. Its median
512-token I/O stall was 16.06 ms. The other three processes showed zero
sampled swap. The second series reversed order and disabled scope swap
for both builds. Keep the series separate.

| Swap limit | Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Lower TTFT |
|---|---:|---:|---:|---:|---:|
| 512 MiB | 16 | 63.22 / 57.57 | 63.55 / 58.00 | 73.10 / 71.21 | 10/10 |
| 512 MiB | 128 | 230.47 / 215.80 | 230.86 / 216.26 | 67.46 / 70.98 | 8/10 |
| 512 MiB | 512 | 734.98 / 674.31 | 735.44 / 674.94 | 66.49 / 67.79 | 10/10 |
| 0 | 16 | 63.25 / 57.04 | 63.66 / 57.46 | 71.56 / 71.51 | 9/10 |
| 0 | 128 | 227.17 / 211.03 | 227.55 / 211.39 | 69.64 / 70.41 | 9/10 |
| 0 | 512 | 731.02 / 671.90 | 731.60 / 672.50 | 67.92 / 67.85 | 10/10 |

All 360 requests including warmups matched saved IDs and token log
probabilities. The fixed worker also matched all 768 previous answers,
the digest of 95,354,880 development logits and five scored resume
cases. The nine original shards passed verification before and after
testing. Decode throughput varied in both directions. These are
MuxRT comparisons. The [independent reference](../gb206-replay/) has
outstanding accuracy and precision differences. No release comparison
is inferred from separate measurements.

## GPU activity

One complete CUPTI capture per build with swap disabled. Values sum
kernel time within each prefill in milliseconds. Projection columns
include joint and standalone channel tiles. Totals exclude gaps and
transfers. The first fixed capture ended before the last 13 readout
markers on sample 8. The device reader rejected it. A fresh complete
capture reproduced all nine sequences and scores.

| Tokens | MXFP8 tiles | BF16 tiles | All kernels |
|---:|---:|---:|---:|
| 16 | 9.95 / 8.50 | 6.31 / 5.37 | 33.39 / 31.01 |
| 128 | 64.55 / 52.64 | 22.22 / 20.17 | 166.66 / 152.73 |
| 512 | 259.79 / 211.85 | 89.79 / 81.38 | 667.58 / 611.70 |

## Reproduction

Use the [input cache build and service instructions](../input-cache/).
Use a fresh process for each launch, in order fixed1, base1, base2,
fixed2, then base3, fixed3, fixed4, base4 with `MemorySwapMax=0`.
GPU UUIDs in service records are replaced with zeros. Use the
[native tracer](../../../../benchmarks/decoder_panel/q4-speed/) in
separate round-zero runs, `q4-speed device` with a 4096-byte marker
and [waves.sh](../exact-products/waves.sh) to summarize kernel records.

Run `bash extensions/mixed-moe/check-experts.sh "$MODEL" "$LAYOUT"`
from the repository root to exercise aligned and shifted weights,
joint grids and short tails. Run the [scored resume test](../../../../benchmarks/decoder_panel/check-resume.sh)
and the [full panel](../native-fp4/panel.sh) with the installed plan.
Run `bash check.sh` here for archived timing, pressure, kernel totals,
resume, answers and development vocabulary digest checks.
