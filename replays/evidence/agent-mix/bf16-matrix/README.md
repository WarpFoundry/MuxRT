# BF16 streaming across active widths and prompt sizes

The initial sweep uses the 11e89b24 worker, MuxRT CLI 0.1.0 and vLLM
0.35.0 on the same RTX 5060 Ti. Both services used the original BF16
checkpoint, full reductions, BF16 KV, 1024 tokens per slot, four
slots, no pruning, prefix reuse or speculative decoding, greedy
sampling and 64 generated tokens. The client sends complete bursts
through the same JSON-lines stream and timestamps each response.

For each model, 24 distinct prompts come from six versioned documents
at lengths 64, 256, 512 and 768. The four active widths rotate across
three passes for 48 bursts and 120 requests per engine. Each shape has
only three samples. The numbers below are the smallest and largest
MuxRT throughput changes over vLLM across the 16 shapes. Native ran
first for each model. Neither the margins nor their signs establish
repeatability, especially for narrow differences.

| Checkpoint | Input through last first token | Decode after all rows started | Equal first / full responses out of 120 |
|---|---:|---:|---:|
| Qwen3-4B | +3.2 to +26.0% | +17.8 to +26.8% | 120 / 44 |
| Qwen3-0.6B | +7.9 to +77.6% | +2.1 to +13.0% | 108 / 52 |
| SmolLM2-1.7B-Instruct | +0.9 to +37.6% | +8.4 to +19.2% | 120 / 65 |

Across repeated input IDs, 24, 22 and 24 unique prompts respectively
had one consistent 64-token continuation on MuxRT. On vLLM these
counts were 7, 13 and 18. This measures reproducibility of greedy
outputs. Free continuation has no exact-answer label here. The sweep
cannot prove accuracy parity. Use separate labeled and likelihood tests.

## Replay

Run from the repository root with the environment in the
[shared-client replay](../four/refresh/shared-client/README.md).
Set CLI to an installed executable and Q4, Q06 and SM to local
checkpoint directories with the archived basenames. The checker
verifies checkpoint files, device, schedule and service settings.
The archived receipts include the worker digest.

```sh
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix
for model in "$Q4" "$Q06" "$SM"; do
    python "$T/bf16_matrix.py" "$model" "$OUT/$(basename "$model")-muxrt.json" --binary "$CLI"
    python "$T/bf16_matrix.py" "$model" "$OUT/$(basename "$model")-vllm.json"
done
python "$T/check_bf16_matrix.py" "$E" "$Q4" "$Q06" "$SM"
```
