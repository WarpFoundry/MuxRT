# Tensor Core dispatch for grouped W4A16 jobs

The experimental worker failed the development gate. Keep the current
[paired scaling worker](../packed-scale/). Across the same 384 prompts
the experimental build answered 232 correctly versus 245 for control.
It lost 20 answers and gained seven. It missed 17 answers correct in
both [Flare passes](../gb206-replay/), up from nine. All 75 prompts
below the dispatch threshold retained their original answers. Holdout
was excluded.

## GPU work

A warp multiplies 16 output channels by up to eight jobs for the same
expert using BF16 operands and FP32 accumulation. Each matrix tile reads
the original E2M1 and E4M3 bytes. The global scale is applied after
accumulation. The job slots, plan, capacity and input IDs stay fixed.
Only the 224-job prefill path uses the new reduction order.

One separate CUPTI capture per build on RTX 5060 Ti. Each cell shows
control / experiment in ms. Expert time sums the grouped, individual
and tensor projections plus SwiGLU. Kernel sums exclude transfer and
host delays. Five of nine traced sequences differed. This comparison
cannot establish equal-quality throughput or a speedup against Flare.

| Tokens | Tensor launches | Expert prefill | All prefill kernels |
|---:|---:|---:|---:|
| 16 | 0 | 21.13 / 21.14 | 41.21 / 41.23 |
| 128 | 390 | 104.67 / 65.73 | 209.98 / 170.49 |
| 512 | 1,482 | 390.87 / 203.78 | 834.60 / 644.60 |

## Where scores begin to differ

The [projection diagnostic](projections.txt) compares the first expert
in layer 19 on eight embedding inputs with the single-job CUDA path.
Three of 4,096 BF16 SwiGLU activations changed.

| Stage | Changed FP32 | Changed after BF16 cast | Relative L2 |
|---|---:|---:|---:|
| Gate and up | 7,450 / 8,192 | 3 | 4.25e-7 |
| Down with identical input | 13,238 / 16,384 | 0 | 1.40e-7 |
| Down with each path's own input | 13,976 / 16,384 | 114 | 6.07e-6 |

The BF16 cast on down outputs is a diagnostic. The actual route
combination consumes FP32. This sample localizes a source of differences
without attributing each changed answer to a particular layer.
The slab rows record job count, differing FP32 elements, peak absolute
error and relative L2. The patch replaces the production equality
assertion with measurements in the disposable test build only.

## Selective recomputation

Two further trial builds kept the original down projection. For each
warp of 32 SwiGLU values, the worker estimated the uncertainty of each
product from the largest gate and up magnitudes in that warp. When the
endpoints rounded to different BF16 values, it repeated both dot products
in the original order. The estimate is heuristic and provides no error
guarantee. The second build uses aligned vector loads and loop unrolling
with the same estimate. Each build reproduced all IDs and scores in
the nine traced requests. Neither reached the control's prefill time,
so neither proceeded to a question panel.

| Tokens | Recompute ms, first / aligned | All prefill kernels ms, first / aligned |
|---:|---:|---:|
| 16 | 0 / 0 | 41.21 / 41.19 |
| 128 | 31.72 / 26.54 | 226.23 / 221.24 |
| 512 | 123.64 / 103.31 | 867.76 / 847.27 |

## Reproduction

Apply one gzip-compressed patch to a clean checkout of eae07a6b with
`gzip -dc PATCH | git apply -`. Trial, fix and fast correspond to full
MMA, selective recomputation and aligned recomputation. Use the
[preload plan](../dynamic-preload/preload.json), the same 18 GiB host
memory and 512 MiB swap limits, and the [single GPU tracer](../../../../benchmarks/decoder_panel/q4-speed/)
at round zero. Run the device command with a 4096-byte output marker
and aggregate with [waves.sh](../exact-products/waves.sh). GPU IDs
in the request logs are normalized.

For trial, run `extensions/mixed-moe/check-experts.sh CHECKPOINT LAYOUT`
and retain stderr lines beginning with stage, activation or slab.
Stage columns give the stage name, element count, unequal FP32 count,
unequal BF16 count, peak absolute error and relative L2. Activation
columns give the total and unequal BF16 counts. Run
`questions/run-q4.sh HOST DEPLOYMENT DEVELOPMENT.json` from the decoder
panel directory. Verify the input IDs against the frozen development
panel, then extract pairs using `jq -s 'map([.id,.token_ids[0]])'`.
Run `bash check.sh` here to verify answer joins, trace comparisons and
prefill totals. The projection measurements require a live GPU rerun.
