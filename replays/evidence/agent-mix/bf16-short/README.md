# Short BF16 prefill on RTX 5060 Ti 16 GB

The rc41 host loaded either the packaged worker or the worker from
201e28b2. Both used the 36-layer BF16 gate cache and 11,293 MiB resident
reservation. Each cached tile now feeds up to 16 input rows. A new
CUDA fixture checks all 15 widths with packed, mixed and raw weights,
including output padding. No decode kernel changed.

## First-token latency

We alternated four fresh processes in old, new, new, old order. Each
ran seven passes on suffixes from the chat fixture. The checker compares
every first token and discards the first pass per process for timing.
It reports the median of 12 sums per arm. Singles of length 1, pairs
of two singletons and 17-row batches serve as boundary controls and are
excluded from the sums.

| Total prompt length | rc41 sum (ms) | New sum (ms) | Reduction |
|---|---:|---:|---:|
| Single, 2–16 | 314.608 | 287.041 | 8.76% |
| Paired, 3–16 | 295.615 | 270.336 | 8.55% |

## Independent continuation check

The second panel contains 16 pairs with 2 through 17 total input tokens.
Each request generates 64 greedy tokens. All 2,048 output IDs matched
across the four runs. These are input fragments for regression testing,
not a task accuracy benchmark. Both engines used the same Qwen3-4B
checkpoint hashes, BF16 weights and KV, 16-token pages, 288 MiB KV,
and no pruning, speculative decoding or prefix reuse.

Each process warmed up once and measured one pass. Both vLLM 0.35.0
runs selected FlashAttention 2 for all 36 layers. The second had the
FlashInfer JIT tools on PATH. Rates are tokens/s for this panel only.

| Engine | Prefill | Decode |
|---|---:|---:|
| vLLM | 419.94 | 96.66 |
| vLLM with JIT tools | 421.75 | 96.66 |
| MuxRT rc41 | 447.65 | 106.05 |
| MuxRT 201e28b2 | 487.27 | 106.03 |

## Reproduction

Use the repository root, a local BF16 checkpoint and the two CLI paths
with their respective plugins. Set OM to the vLLM Python executable.
Run the vLLM command once per environment. The last command checks the
committed data without requiring a GPU.

```bash
T=replays/benchmarks/native_stock
Z=replays/evidence/agent-mix/bf16-short
python3 "$T/tail_replay.py" "$BF" "$BASE_BIN" "$NEW_BIN" short.json --short
args=(--pairs --audit-config --pair-panel "$Z/panel.json" --repeats 1)
python3 "$T/phase_bench.py" native "$BASE_BIN" "$BF" old.json "${args[@]}"
python3 "$T/phase_bench.py" native "$NEW_BIN" "$BF" new.json "${args[@]}"
python3 "$T/phase_bench.py" vllm "$OM" "$BF" control.json "${args[@]}" --vllm-block-size 16
python3 "$T/check_short_gate.py"
```
