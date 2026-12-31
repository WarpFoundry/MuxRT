# Mixed MoE matrix worker on RTX 5060 Ti

The optional worker builds from the engine tree. The default worker is unchanged. Use the [build and regression commands](../../../../../extensions/mixed-moe/matrix/) with the original mixed FP4-Local checkpoint and the pinned preload plan. Run `bash check.sh` here to check the archived comparisons without a GPU.

## Scheduling experiment

Each warp reuses the same decoded FP4 weight fragment for up to four eight-row BF16 matrix operations. The accumulator for each row visits K in the same order. The smaller gate replay still uses one eight-row block. The two workers shared the same original nine shards and execution descriptor.

Native first-step medians in milliseconds, five measured prompts per length per run. The process order was control, trial, trial, control. Each process handled 45 requests including warmups. The first control at 94703c6d also served as the initial regression run. Other checks took place between runs. All 180 requests reproduced the archived [prototype](../routed-activation/) token IDs, winning scores and cache counters.

| Input tokens | 16 jobs, first | 32 jobs, first | 32 jobs, second | 16 jobs, second |
|---:|---:|---:|---:|---:|
| 16 | 37.83 | 38.12 | 38.33 | 38.20 |
| 128 | 139.60 | 135.36 | 136.54 | 139.85 |
| 512 | 343.15 | 321.14 | 322.26 | 344.67 |

The trial was faster in all ten pairs at each longer length. Short requests and decode showed no consistent gain.

The separate 16-job CUPTI trace used the [prefill interval](../prefill-workspace/activity.awk) with tensor_wave classified as routed, mx_span and mx_tile as MX, and partitioned projections and paired_norm as BF16. At 512 tokens the median native first step was 344.04 ms. Routed kernels took 142.59 ms. Uncovered device transfers and memory operations took 9.21 ms. Each metric has its own median.

## Service regression

Both workers reproduced all 384 development winners, scores and cache counters. The 32-job results are included here for direct comparison with the frozen prototype. Development accuracy remains 249/384, including six misses on questions Flare answered correctly twice. The holdout was excluded.

Each installed worker served 45 requests with the same release host, q4-speed client and descriptor as the [previous service run](../routed-activation/service/). Both matched all 720 generated IDs and token log probabilities from that run. These were separate MuxRT runs. There was no simultaneous Flare comparison.

| Inputs | Jobs | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|---:|
| 16 | 16 | 37.93 | 38.36 | 73.93 |
| 16 | 32 | 37.77 | 38.06 | 74.02 |
| 128 | 16 | 139.32 | 139.72 | 66.90 |
| 128 | 32 | 137.47 | 137.85 | 73.72 |
| 512 | 16 | 347.06 | 347.58 | 71.25 |
| 512 | 32 | 320.88 | 321.31 | 71.41 |

The [historical Flare run](../gb206-replay/) measured 276.13 ms for device prefill and 281.97 ms for client TTFT at 512 tokens. The gap remains open. These results cannot establish release parity.
