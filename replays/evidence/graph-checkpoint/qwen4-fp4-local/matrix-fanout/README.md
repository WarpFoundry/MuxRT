# Shared-input MXFP8 scheduling

The opt-in uniform worker now assigns a warp to a destination before entering the common reduction. The group shares one packed input. Output pointers, strides, scales and accumulation order stay local to each projection. The CUDA extension owns the schedule and uses the existing scratch allocation. The host, model files and plugin contract are unchanged.

## Native measurements

On the RTX 5060 Ti each cell reports median first-step ms / subsequent tokens per second with full vocabulary readout. Each process ran the same 45 requests, with two warmups for each measured prompt and five measurements per length. The table follows execution order. Some runs overlapped host compilation or model preparation. These measurements are exploratory and unpaired.

| Run | 16 | 128 | 512 |
|---|---:|---:|---:|
| join1, reduction inside target loop | 51.43 / 50.48 | 115.06 / 49.87 | 277.12 / 48.31 |
| base1, 5419fa1b | 55.29 / 56.65 | 117.65 / 55.97 | 281.32 / 54.37 |
| pre1, grouping on multiple rows only | 52.62 / 57.24 | 116.29 / 56.37 | 278.98 / 54.28 |
| sel1, select before reduction and specialize one row | 52.09 / 61.52 | 117.30 / 60.46 | 277.49 / 58.20 |
| cta1, four warps per decode block | 51.13 / 61.28 | 114.71 / 60.10 | 277.70 / 58.01 |
| final, integrated one-warp decode | 51.62 / 61.50 | 113.92 / 60.56 | 277.48 / 58.43 |

All six runs matched the [previous worker](../matrix-history/) on 720 IDs, winning logits and cache counters. The integrated run also reproduced all 42 history checks and 384 development responses. Within MuxRT, 39,482,880 FP32 scores matched fresh recomputation. Development stayed at 247/384 with 15 and 12 misses against the two [Flare passes](../gb206-replay/), eight in common. No holdout run. The accuracy gate remains open.

## Decode trace

For the third 512-token request, the 2,048-column MXFP8 kernels fell from 230 launches and 6.159 ms to 80 launches and 4.923 ms per step. These are summed kernel durations averaged over 15 decode intervals. They exclude other kernels, copies and launch gaps.

To reproduce the native and service runs, use the [uniform procedure](../matrix-history/#reproduction) with this revision. The historical variants apply joint, pre, sel and cta patches separately with `gzip -dc PATCH.gz | patch -p1` from extensions/mixed-moe at 5419fa1b. Use the same direct harness with the 45 speed requests. Binary and input hashes are in [binaries.sha256](binaries.sha256).

For the trace, use speed lines 3, 6 and 9 in one process under [kernel_trace.cpp](../../../../benchmarks/native_stock/kernel_trace.cpp) with memory tracing enabled. Sort by start time. Keep the last 16 full score copies (993,280 bytes each, device to host) and the mx_span kernels containing Li2048 between them. The archived TSV files contain only these rows. Run `bash check.sh` here to verify the archived results.

## Installed service

All 720 IDs and log probabilities matched the previous installed worker. The GPU UUID is redacted. Host file discovery overlapped part of the run.

| Tokens | Device prefill ms | Client TTFT ms | Next 15 tokens ms | Decode tokens/s |
|---:|---:|---:|---:|---:|
| 16 | 52.35 | 52.82 | 241.86 | 62.02 |
| 128 | 113.35 | 113.69 | 244.31 | 61.40 |
| 512 | 281.61 | 281.95 | 253.57 | 59.16 |

At 512 tokens, decode rose from 55.34 to 59.16 tokens/s while device prefill increased from 279.33 to 281.61 ms. The historical Flare run measured 57.40 tokens/s and 276.13 ms. These independent measurements cannot establish parity. The new schedule remains opt-in.
