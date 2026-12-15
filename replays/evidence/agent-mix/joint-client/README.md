# Qwen3-4B BF16 client comparison

The [Joint experiment](../bf16-order/README.md) on RTX 5060 Ti and
default vLLM 0.35.0 used the same BF16 files, tokenizer, BF16 KV,
page size, session limits and greedy requests without prefix caching,
pruning, quantization or speculation. Default reduced precision BF16
matmul reductions remained enabled in Torch. MuxRT uses CUDA 13
cuBLAS BF16 products with FP32 compute and the default reduction policy.
Internal operations can differ, especially in Decode.

## Independent questions

We recorded the worker digest before preparing another 64 questions
per subject, excluding all 1152 prior IDs. Both engines returned the
same token on all 768 new requests. Scores were 139/384 plain and
160/384 with the answer prefix. These include 102 and 3 invalid
responses respectively, counted as misses. The two formats use the
same questions. The earlier 2304 responses are development data.

## Client times

The client measures from JSON submission through receipt of the
complete response, including pipes. For each of 16 fixed prompts it
alternates the order of one-token and 64-token requests. It checks
first-token consistency within each engine. Each process warms up
before measurement. The order was vLLM, MuxRT, MuxRT, vLLM.
The table reports the median of two trials per engine.

| Engine | One token ms | Prompt tok/s | Decode tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| MuxRT | 33.53 | 4267.19 | 50.37 | 49.83 |
| vLLM | 35.15 | 4069.73 | 48.63 | 48.10 |

Prompt rate divides the input count by the one-token requests' total
time. It includes first-token selection. Decode divides 1008 by the
difference between 64-token and one-token total times in seconds.
Wall uses all 1024 generated tokens and the 64-token request times.
The estimates favor MuxRT by 4.85% and 3.57% for prompt and decode
on these short inputs, one outstanding request and this particular GPU.
The workload does not establish a throughput win at higher concurrency.

Within each engine the timed responses matched the earlier phase
runs. Between engines, 11 of 16 generations matched through token 64.
The other five shared 37, 55, 43, 17 and 10 tokens respectively before
diverging. Single-token accuracy cannot establish long-form quality.

## Reproduction

Use the bf16-order output and its environment, plus the same MMLU-Pro
test Parquet in DATA. The checker uses archived sibling references.

```sh
z=replays/evidence/agent-mix/joint-client
bash "$z/replay.sh"
python3 replays/benchmarks/native_stock/check_joint.py "$z"
```
