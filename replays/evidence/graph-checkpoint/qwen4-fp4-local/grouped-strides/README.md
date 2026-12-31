# Grouped expert prefill on RTX 5060 Ti

The W4A16 dispatcher specializes aligned groups with hidden size 2048
and expert width 512. Gate and up projections unroll two iterations,
down projections four. Jobs still use their original input and output
indices. Each lane accumulates in the same order with a stride of 128.
The input activations stay BF16 and weights and scales stay packed.
Other dimensions retain dynamic indexing.

## Service results

Compare d8cfe9c8 (base) with the grouped worker (wave) on the same
[Qwen4 FP4 input cache plan](../input-cache/inputs.json). All processes
used a 20 GiB memory limit with swap disabled and the original host
and client. Each process ran five rounds with two warmups and one
measured request per length per round. Each pair below gives the base
and wave medians over ten measurements each. Decode covers the 15
intervals after the first token. The last column counts matched requests
where wave delivered the first token sooner.

| Series | Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Lower TTFT |
|---|---:|---:|---:|---:|---:|
| 1 | 16 | 56.54 / 56.10 | 56.94 / 56.49 | 74.24 / 71.33 | 8/10 |
| 1 | 128 | 220.58 / 211.12 | 221.05 / 211.53 | 70.23 / 67.02 | 8/10 |
| 1 | 512 | 669.84 / 644.36 | 670.51 / 644.93 | 67.74 / 67.37 | 10/10 |
| 2 | 16 | 57.42 / 56.84 | 57.66 / 57.19 | 68.65 / 71.48 | 8/10 |
| 2 | 128 | 209.85 / 208.72 | 210.22 / 209.14 | 65.85 / 67.46 | 8/10 |
| 2 | 512 | 670.04 / 643.81 | 670.63 / 644.41 | 67.22 / 67.37 | 10/10 |

The table describes warm service. On the first request in each fresh
process, the first token took 33.45–40.41 seconds for base and
31.58–42.95 seconds for wave. Peak sampled anonymous host memory
reached 18,703 and 18,712 MiB respectively.

All 360 requests including warmups matched the previous token IDs and
log probabilities. Decode throughput fell in series 1 and rose in
series 2. The 28 decode symbols had identical disassembled instruction
lines and launch counts across builds. No consistent decode gain was
observed. These series compare two MuxRT workers. The [independent
Flare comparison](../gb206-replay/) remains open.

The installed worker matched all 768 prior answers, the digest of
95,354,880 development scores and five scored resume cases at lengths
16, 128, 512, 513 and 1009. All nine checkpoint shards passed the same
verification before and after testing. The 20 misses shared across
both historical Flare passes remain unresolved.

## GPU profiles

One complete CUPTI profile per build. Sums in milliseconds exclude
transfers and gaps. The first trial (large) specialized only the
224-job capacity. Its 16-token kernel sum rose from 31.00 to 33.61 ms.
The final dispatch covers smaller capacities too.

| Tokens | Gate and up | Down | All prefill kernels |
|---:|---:|---:|---:|
| 16 | 7.976 / 7.052 | 4.917 / 3.994 | 30.989 / 29.164 |
| 128 | 36.987 / 33.698 | 25.238 / 19.751 | 152.416 / 144.082 |
| 512 | 133.251 / 121.323 | 93.832 / 71.653 | 610.863 / 577.011 |

Two earlier wave captures ended with 15 and 3 of 16 readout markers
on the final sample. Both were discarded. A delay before closing the
pipe failed to resolve the truncation. The host now allows traced
workers up to five seconds after closing stdin to flush pending records.
The final base and wave traces used this host and recorded normal exits
after 584 and 592 ms, beyond the previous 500 ms limit. Ordinary service
retains its original shutdown deadline.

## Reproduction

Follow the [input cache instructions](../input-cache/) with SM120a
builds and MemorySwapMax=0. Start fresh processes in order wave1,
base1, base2, wave2, then base3, wave3, wave4, base4. Archived GPU
UUIDs are masked. Use the [native tracer](../../../../benchmarks/decoder_panel/q4-speed/)
in separate round-zero runs with a 4096-byte marker and summarize
using [waves.sh](../exact-products/waves.sh). For the earlier initial
and large profiles use the original host and d8cfe9c8, applying
the decompressed large.patch.gz only for large in a disposable tree.

Run the [scored resume test](../../../../benchmarks/decoder_panel/check-resume.sh)
and [full panel](../native-fp4/panel.sh) with the installed worker.
Run `bash check.sh` here to recheck saved results. It prints the arm,
prompt length, grouped gate and up time, grouped down time and total
prefill kernel time. With both recorded binaries available, run
`bash compare-code.sh BASE_WORKER WAVE_WORKER` with cuobjdump on PATH.

## Where prefill time goes

The raw base and wave traces had no overlapping compute kernels in
any measured prefill. For these captures we can subtract kernel time
from the union of device activity to count time occupied solely by
copies and memory sets. This avoids counting concurrent transfers
twice. Run `bash budget.sh wave /absolute/path/to/worker.tsv` with a
fresh corresponding wave.json and wave.tsv to verify this condition.
Without the raw trace the script only recalculates the breakdown,
assuming serial kernels.

| Tokens | Projection tiles | Grouped experts | Other kernels | Copy/set only | Idle | Device span (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 13.882 | 11.046 | 4.236 | 11.743 | 17.213 | 58.120 |
| 128 | 73.027 | 53.450 | 17.604 | 29.548 | 25.926 | 199.556 |
| 512 | 293.118 | 192.976 | 90.916 | 42.220 | 41.848 | 661.078 |

Projection tiles include joint_tile and channel_tile for both BF16
and MXFP8. At 512 tokens these kernels alone take longer than the
historical Flare diagnostic device span of 276.13 ms. With all other
costs held fixed, even removing their entire duration leaves 367.96 ms.
Closing the gap therefore requires changes across multiple categories.
At 16 tokens the raw device span increased despite faster kernels.
Use the repeated service series above for client latency.
