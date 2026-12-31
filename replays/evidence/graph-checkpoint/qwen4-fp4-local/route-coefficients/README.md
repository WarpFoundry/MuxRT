# Passing route coefficients with the reduction launch

The router returns selected IDs and scores to the host. After that read,
the worker queues the shared expert and computes route probabilities
on the CPU. A synchronous copy of those probabilities used to wait for
the shared branch before the worker could submit routed work. The trial
passes up to 4,608 FP32 coefficients as read-only kernel arguments.
The order of normalization, assignment, accumulation and cache access
stays fixed. Single rows keep a compact argument. Larger batches fall
back to the original workspace transfer.

## Checks on RTX 5060 Ti

The [full-logit probe](../warp-projections/) matched the control digest
for 1,080 rows across 90 requests. Median first step for rotating
512-token inputs fell from 633.25 to 620.78 ms in this diagnostic, but
the 24 development prompts rose from 496.26 to 516.14 ms. This run
overlapped a host build. Use the separate service runs below for timing.
The [expert tests](expert-check.txt) compared repeated routes against
the original reference at 127, 128, 129, 511, 512 and 513 rows with
two cache sizes. Only the harness exercises 513 rows. The engine still
limits chunks to 512.

## Service

The original nine shards and [execution plan](../input-cache/inputs.json)
were unchanged. Each fresh process used two warmups and one measured
request per length in each of five rounds. All 2,880 generated IDs and
token log probabilities including warmups matched the archived service
trace. UUIDs in the logs are zeroed. Neither the development diagnostic
nor the service comparison establishes accuracy or speed parity with Flare.

The table gives pooled medians across ten measured requests per length
in baseline / candidate order. The last column counts lower TTFT for
the same round and sample. Process order was base1, candidate1,
candidate2, base2. No process used swap.

| Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Lower TTFT |
|---:|---:|---:|---:|---:|
| 16 | 57.89 / 55.74 | 58.25 / 56.13 | 68.60 / 70.70 | 6/10 |
| 128 | 207.40 / 204.54 | 207.83 / 204.93 | 68.23 / 69.88 | 8/10 |
| 512 | 637.29 / 629.83 | 637.90 / 630.37 | 68.02 / 67.66 | 9/10 |

Both process pairs improved prefill and TTFT at all three lengths.
At 512 tokens decode rose slightly in the first pair and fell in the
second, with a pooled loss of 0.54%. The large argument only applies to
multi-row work. These data do not isolate a cause for decode variation.

Run `bash check.sh` to verify sources and recompute all service reports.
Run `bash replay.sh MODEL` with CUDA_HOME and nlohmann/json headers to
rebuild and repeat the comparison. Both scripts need a full checkout.
