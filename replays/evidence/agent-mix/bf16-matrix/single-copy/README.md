# Single-copy BF16 projections under smaller memory budgets

On RTX 5060 Ti we repeated the [isolated client experiment](../isolated/README.md)
with the same inputs, unmodified BF16 checkpoints, decoding settings,
four slots and process order (vLLM 0.35.0, MuxRT, MuxRT, vLLM).
The CUTLASS worker at ffbfaa85 used bf16_single_copy=true in the
installed qk-norm and plain descriptors. Keep the source sequence
profiles unchanged. The native planner enforces the budget. For vLLM
we only check sampled usage. Process-group sampling every 20 ms can
miss peaks.

| Model | Budget MiB | Peak MiB M/V | Input gain forward / reverse | Decode gain forward / reverse | Correct M/V |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 2100 | 1742 / 2022 | +29.71% / +54.36% | +7.58% / +9.63% | 17 / 17 |
| SmolLM2-1.7B-Instruct | 4600 | 3790 / 4552 | -29.90% / -28.32% | +17.67% / +17.30% | 21 / 21 |

Input includes scheduling through first output delivery. The test does
not isolate GPU prefill. SmolLM2 fails the input gate in both orders
despite higher end-to-end throughput. Restoring BF16 projections to
scratch before GEMM adds work on this path.

All MuxRT streams match the previous dual-layout MuxRT archive token
for token in both orders. Against vLLM both engines got the same
subset right. Before EOS only SmolLM2 add/1 differed, with both wrong.
The small task set cannot establish general accuracy parity.

## Recheck

Follow the linked environment setup. The second check should exit 1.

```bash
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/single-copy
for model in "$Q06" "$SM"; do
    plugin=qk-norm
    cap=2100
    if [ "$model" = "$SM" ]; then plugin=plain; cap=4600; fi
    python "$T/check_client_burst.py" "$E/$(basename "$model")" "$model" bf16 \
        --sequence-profile "extensions/dense-cuda/$plugin/plugin.json" \
        --seed 93624173 --isolate-first --width 4 --budget-mib "$cap"
done
```
