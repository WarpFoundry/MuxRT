# Long prefill on the pinned host plan

On the RTX 5060 Ti, long prefill spends most of its time in two groups
of kernels. Even eliminating either group in isolation would leave more
kernel time than the [earlier Flare prefill](../gb206-replay/device/prefill.json)
at 512 tokens. Prioritize a joint schedule for dense and routed work.
Keep the existing production worker until a candidate passes the quality
and timing gates.

## Measured GPU activity

[CUPTI capture](activity.txt) of the [pinned plan](../pinned-preload/)
on 525f33a2. Each column gives a separate median in milliseconds over
five measured requests. The native interval starts at request dispatch
and includes the full vocabulary readback. It differs from service TTFT
and from device-only prefill. The [classifier](../prefill-workspace/activity.awk)
groups kernels by name. MX includes activation rounding. Routed includes
expert projections and route reduction. Memory is the part outside kernels.

| Tokens | Native interval | Kernels | MX | Routed | BF16 | Recurrence | Attention | Other kernels | Memory | Idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 38.99 | 29.60 | 9.87 | 11.77 | 5.44 | 1.07 | 0.10 | 1.31 | 5.34 | 2.25 |
| 128 | 156.42 | 142.76 | 53.77 | 55.12 | 20.26 | 7.74 | 2.05 | 3.68 | 7.42 | 5.44 |
| 512 | 562.64 | 551.97 | 205.62 | 195.23 | 72.00 | 34.87 | 29.80 | 14.39 | 3.47 | 7.53 |

## How much work must change?

The [calculation](budget.jq) first checks that the named kernel times
sum to the kernel union on each measured request. It excludes memory
and idle time entirely. It subtracts each group within a request before
taking medians. At 512 tokens, removing MX leaves 346.32 ms and removing
routed work leaves 356.62 ms. Removing both leaves 151.09 ms.

For planning only, use the earlier 276.13 ms reference median as a
hypothetical ceiling. Holding the rest of each request fixed, divide
the combined group time by the remaining allowance. The median required
speedup is 3.21×. This sensitivity calculation ignores changes to overlap,
other stages and launch overhead. It does not establish a hardware limit,
a matched comparison, or equivalence of the two engines. The original
[reference repeatability and precision issues](../gb206-replay/) remain.

## Exact-output screens

One process per variant in table order, without CUPTI. Each used the same
[90 requests](../restore-counts/), actual pinned allocation of 6,936,330,240
bytes and full FP32 vocabulary readback. Each digest matched the original
1,080 rows. The counts are registers per thread from ptxas on the aligned
2,048- and 4,096-column MXFP8 paths. Times are native first-step medians
in ms with changing prompts. Neither trial advanced to service testing.

| Variant | Registers | 16 | 128 | 512 | Development subset |
|---|---:|---:|---:|---:|---:|
| Lean | 190 | 37.35 | 158.70 | 581.41 | 273.01 |
| Warp | 124 | 37.22 | 161.63 | 602.93 | 274.46 |
| Control | 231 | 37.16 | 150.48 | 552.70 | 267.91 |

Lean unrolls one iteration in place of two. Warp maps each independent
column chain to one thread, then reduces 32 partials per warp. The
control assigns adjacent chains to each of 64 threads. All three retain
the original addition order. Register count alone did not predict latency.

Run `bash check.sh` for the archived timings, hashes and budget checks.
With CUDA_HOME and CUPTI_ROOT set on SM120a, use
`bash replay.sh MODEL LAYOUT DEVELOPMENT.json` for the live replay.
The capture checks all 45 requests against the saved control IDs and
winning scores. Full vocabulary comparisons use the separate untraced runs.
