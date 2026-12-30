# Scheduling NVFP4 expert reads on the RTX 5060 Ti

The worker checks the three matrix addresses when constructing each group.
Every NVFP4 row contains whole blocks of 16 codes, so all four-code reads
in that row have the same alignment. One misaligned matrix selects the
existing checked single-job path for the wave. The row order, scatter
slots, reduction order, weights, scaling and activation types stay fixed.

## Service measurements

Use the original Qwen4 FP4 shards and [A16 plan](../routed-batches/a16.json).
These are medians across ten timed requests per build per length. Each
process ran five rounds with two warmups and one measurement per length
per round. Order was base, guard, guard, base. Each request generated
16 tokens at concurrency one. All 180 requests reproduced the frozen
IDs and token scores, including warmups.

| Input tokens | Base / guard TTFT (ms) | Base / guard decode (tokens/s) |
|---:|---:|---:|
| 16 | 115.20 / 104.35 | 58.00 / 62.44 |
| 128 | 385.24 / 367.91 | 59.30 / 63.63 |
| 512 | 1,216.68 / 1,154.26 | 60.10 / 64.08 |

Both pairs showed lower TTFT, with considerable variation between runs.
The decode kernel subtotal barely moved in the separate traces below.
Single-token requests still use the checked path. The measured client
throughput difference cannot be attributed to faster grouped decode.

## Candidate selection

The table sums the GPU time for grouped_wave, project_wave, activate_wave
and swiglu, including shared SwiGLU calls. Each build had one separate
CUPTI capture. The final column covers 15 decode intervals for the
512-token prompt. Units are milliseconds. Copies and waiting are excluded.

| Build | Prefill 16 | Prefill 128 | Prefill 512 | Decode 512 |
|---|---:|---:|---:|---:|
| base | 29.263 | 144.500 | 526.990 | 48.792 |
| dual | 29.258 | 140.624 | 530.199 | 48.682 |
| scale | 31.014 | 164.302 | 622.355 | 50.786 |
| align | 29.119 | 149.108 | 554.655 | 48.762 |
| guard | 28.113 | 137.811 | 500.249 | 48.807 |

Dual fused gate, up and SwiGLU in wide grouped batches. It removed 2,496
launches at 512 tokens but increased the subtotal. Scale kept exact E2M1
times E4M3 products in packed binary16 until widening to FP32. Align moved
weight checks out of the inner loop and unrolled it twice. Guard kept the
checks without explicit unrolling. Only guard advanced to service and
question tests. Total prefill kernel time at 512 tokens changed from
1,024.16 to 996.23 ms. This alone still exceeds the prior independent
[Flare prefill span](../scattered-reads/).

## Reproduction

Start from 05082dae. Apply one compressed patch with
`gzip -dc FILE.patch.gz | git apply` in a fresh checkout for each trial.
Use fusion for dual and the build name for the other patches. Build via
`extensions/mixed-moe/build.sh PLUGINS PLAN` and import with 2,048 context
tokens and one session. Follow the [client and tracing procedure](../dense-pairs/)
with [waves.sh](../exact-products/waves.sh). Run `bash check.sh` here to
verify prompts, token scores, trace totals, service medians, scored
continuations and both panels. Hardware identifiers are normalized.

The [native expert test](../../../../../extensions/mixed-moe/check-experts.cu)
also shifts gate, up and down addresses separately in the second group.
It compares every scattered FP32 value against independent jobs for both
activation policies. The two frozen panels reproduced the previous 245
and 248 correct answers. The [independent comparison](../gb206-replay/)
still has 20 misses on questions Flare answered correctly twice. No new
Flare service samples are included.
