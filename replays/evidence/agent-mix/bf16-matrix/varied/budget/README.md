# Qwen3-4B BF16 under a shared 10,000 MiB acceptance limit

This repeats the [varied streaming schedule](../README.md) with the same
adaptive CUDA worker and a release host built from 7a3e254e. The model,
tokenizer, workloads, GPU, KV capacity and decoding rules are unchanged.
This is a regression run on known prompts. Both services start fresh for
each order. The orders are vLLM then MuxRT, followed by MuxRT then vLLM.

Use the commands in the parent directory with `--budget-mib 10000` added
to both client_burst.py and check_client_burst.py. The client sets the
discovered native pool's memory_limits_mib before resolving the live plan.
The 10,000 MiB ceiling admits the native base and excludes even the first
1,296 MiB gate cache. Neither MuxRT run selected an extra layout.

An NVML sampler sums compute process memory within the service's new
process group on GPU 0 from launch through the last response, including
warmup, with a 20 ms wait between samples. Both sampled peaks must fit.
The vLLM adapter keeps its original explicit KV allocation. The common
limit is checked against observed consumption, with no driver quota on
either engine. Sampling can miss transient allocations. The two extra
resolve calls for domain discovery and budget application are outside
service timing and monitoring. Neither cold-start time nor isolated
kernel speed is measured here.

To recheck the compressed receipts from the repository root, set MODEL
to the same local Qwen3-4B checkpoint and run

```sh
python replays/benchmarks/native_stock/check_client_burst.py \
  replays/evidence/agent-mix/bf16-matrix/varied/budget/Qwen3-4B \
  "$MODEL" bf16 --stream --vary-width --seed 93624173 --budget-mib 10000
```

## Results

| Order | Engine | Sampled peak MiB | Input tok/s through last first token | Subsequent tok/s | Mean / p95 TTFT ms | Correct |
|---|---|---:|---:|---:|---:|---:|
| 1 | vLLM | 8966 | 5532.05 | 125.90 | 160.91 / 455.23 | 60/64 |
| 1 | MuxRT | 8688 | 6051.15 | 127.74 | 142.93 / 433.54 | 60/64 |
| 2 | MuxRT | 8688 | 6056.40 | 127.78 | 142.75 / 433.27 | 60/64 |
| 2 | vLLM | 8870 | 5705.19 | 126.27 | 158.98 / 453.38 | 60/64 |

Input throughput rose 9.38% and 6.16%. Subsequent throughput rose
1.46% and 1.19%. vLLM delivered 24 and 12 early decode tokens before
the common boundary, MuxRT zero. The subsequent gains are small relative
to the prior projection-cache run. The orders do not establish stability
across machines or repeated launches.

Both engines returned identical token IDs before the first EOS on all
64 requests in each order. With forced 64-token generation, 17 and 18
rows differed after EOS. All four missed answers were shared. This leaves
the [separate subject accuracy issue](../../unseen-subjects/README.md) open.
