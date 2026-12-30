# Batched BF16 routing and dense projections

The RTX 5060 Ti completed the 512-token prefill with 110 ms less kernel
time. The worker reads adjacent BF16 columns together when both addresses
are four-byte aligned and the column count is even. It keeps independent
FP32 accumulation chains. The four-channel path now starts at 256 output
channels for BF16, with the existing 512-channel threshold for MXFP8.
The expert router and shared gate use the same bounded projection batches
as the dense layers, with independent strides in the score buffer.

| Input tokens | TTFT ms, base / dual | Decode tokens/s, base / dual | Prefill kernels, base / dual | Kernel sum ms, base / dual |
|---:|---:|---:|---:|---:|
| 16 | 114.22 / 96.89 | 61.66 / 62.37 | 2,116 / 2,194 | 52.12 / 51.43 |
| 128 | 401.76 / 368.35 | 56.96 / 63.28 | 3,052 / 3,130 | 286.07 / 263.59 |
| 512 | 1,318.88 / 1,172.26 | 60.74 / 61.92 | 11,542 / 12,091 | 1,137.67 / 1,027.64 |

## Measurement

Build the mixed MoE worker at cf6faae5 (base) and 80b39313 (dual)
using the [A16 plan](../routed-batches/a16.json) and import the same
nine original FP4 shards with 2,048 context tokens and one session.
Use [q4-speed](../../../../benchmarks/decoder_panel/q4-speed/) with
probe-muxrt 5 in base, dual, dual, base order. Each of five rounds
has two warmups and one measured request per length, with 16 generated
tokens. Client columns pool ten measured requests per length per build.
Both runs improved TTFT at all lengths. The 512-token decode comparison
reversed between runs. Treat the throughput change as inconclusive.

Kernel counts and sums come from one separate CUPTI run per build,
base first, using the same [wave aggregation](../exact-products/waves.sh).
At 512 tokens the BF16 projection subtotal fell from 199.45 to 89.53 ms.
Separate narrow and wide grids and chunked router launches increased
the number of launches. Grouped expert projections still consumed
526 ms in the new trace. Kernel sums exclude gaps and transfer time.

Run `bash check.sh` in this directory. The script checks the replay
outputs against frozen IDs and scores, recomputes timing medians,
checks trace totals and compares the two panels by question ID.
Run `extensions/mixed-moe/check-experts.sh CHECKPOINT LAYOUT` to
exercise the channel dispatch against scalar reductions including a
256 by 8,192 matrix, misaligned weights and multi-tile groups.

Both panels reproduced the previous 245 and 248 correct answers with
no token changes. This internal comparison leaves the 20 misses on
questions answered correctly in both [Flare passes](../gb206-replay/)
unresolved. No independent speed or accuracy pass is claimed.
