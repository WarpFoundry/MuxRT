# Qwen3-4B packaged inference

The rc34 Linux archive built from the sources in 2e869a50 has SHA-256
`22fd64c2f62e82b695ab05f7aa162ed2f9c9cf906171d0ce92784b07640a01bc`.
These are local runs on one RTX 5060 Ti. The CLI recipe and the benchmark
directory refer to the same configuration, tokenizer and weight hashes.
The benchmark passes a complete local directory to both engines.

The [paired workload](../paired-quality/README.md) uses separate timing,
first-token and full-answer panels. Every engine uses two prequeued
requests, BF16 KV, a 1,024-token context, greedy generation, no prefix
caching, no pruning and no speculative decoding. Each timing process runs
a warmup pair and three trials. Rates below are medians in tokens/s.
The vLLM 0.35.0 controls run in separate processes with and without
FlashInfer JIT available. Both select FlashAttention. The FlashInfer
directory includes extracts of backend selection and autotuning logs.
Greedy decoding does not exercise top-p or top-k sampling.

| Precision | Engine | Prefill | Decode | MMLU-Pro plain | Short answers |
|---|---|---:|---:|---:|---:|
| BF16 | MuxRT | 5467.01 | 96.71 | 137/384 | 28/32 |
| BF16 | vLLM | 5422.43 | 96.40 | 137/384 | 28/32 |
| BF16 | vLLM with FlashInfer | 5428.70 | 96.37 | 137/384 | 28/32 |

All BF16 first tokens and all forced continuations matched both controls.
The gains are below 1% and may vary with load or clock speed. These results
only cover the specified workload and GPU.

Use the [frozen plain panel](../paired-quality/README.md) for both audits.
The checker pins the packaged worker and compares both engines' inputs,
full file lists, recipe hashes, observed vLLM settings, widths and outputs.

```sh
T=replays/benchmarks/native_stock
Z=replays/evidence/agent-mix/recipe-pairs
python "$T/check_recipe_pairs.py" "$Z" bf16 "$BF" plain.json --require-gains
python "$T/check_recipe_pairs.py" "$Z" bf16 "$BF" plain.json --flashinfer --require-gains
```
