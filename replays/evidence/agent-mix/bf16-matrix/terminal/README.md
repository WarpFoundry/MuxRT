# Terminal BF16 projections on RTX 5060 Ti

The dense worker collects just the final residuals and attention outputs
before the last output and MLP projections on eligible prefills.
The [worker description](../../../../../extensions/dense-cuda/README.md#dense-cuda-worker)
covers the first-use comparison and its limitations. The 256-row
threshold is a deployment choice tested here on one GPU.

## Worker comparison

The [document matrix](../README.md) uses 24 distinct prompts per model.
All 120 continuations of 64 tokens per model matched the 0a59dc06
worker. The sum of client prefill times over the 36 bursts with 256,
512 or 768 tokens per request fell from 3454.92 to 3368.74 ms on
SmolLM2 and from 1132.69 to 1109.39 ms on Qwen3. These are one
comparison per model with opposite worker orders. Some individual
shapes slowed down. The separate boundary replay changed none of 108
eight-token continuations per model. It includes single spans, unequal
pairs, swapped boundaries, and totals around 256.

## SmolLM2-1.7B-Instruct vs vLLM 0.35.0

Both engines used the same unpruned checkpoint and tokenizer, full
BF16 reductions, BF16 KV, greedy generation, four slots of 1024 tokens,
16-token pages, no prefix reuse and no speculation. MuxRT used
`row-cache-24` with additional resident weight views. KV budgets match.
Total resident memory may differ. The first native run also served as
the worker comparison above. Other model runs intervened before the
first vLLM run. Each service was started fresh and run in isolation.

| First engine | Prefill change across 16 shapes | Decode change across 16 shapes | Prefill at 2 × 768 | Decode at 2 × 768 |
| --- | --- | --- | --- | --- |
| MuxRT | +3.6 to +32.3% | +10.0 to +20.4% | +4.0% | +16.4% |
| vLLM | +2.5 to +32.2% | +9.2 to +21.3% | +4.6% | +16.0% |

Prefill ends on delivery of the last first token. Decode counts tokens
delivered after that boundary. Each shape has three samples per order.
These ranges are observations, without a statistical guarantee.
The document continuations differ between engines and lack answer
labels. This comparison cannot establish SmolLM2 accuracy parity.

## Replay

Use the [matrix environment](../README.md) and the same checkpoint
basenames. Set OLD and NEW to installed CLIs built with the previous
and current workers. The following commands audit archived data and
show how to collect replacement trials in a separate output directory.

```bash
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/terminal
for order in ab ba; do
    python "$T/check_bf16_matrix.py" "$E/$order" "$SM"
    python "$T/check_bf16_terminal.py" "$SM" "$E/previous" "$E/$order"
done
for model in "$SM" "$Q06"; do
    name=$(basename "$model")
    python "$T/bf16_terminal.py" "$model" "$E/$name.json"
    python "$T/bf16_terminal.py" "$model" "$OUT/$name.json" --binaries "$OLD" "$NEW"
    python "$T/bf16_matrix.py" "$model" "$OUT/$name-muxrt.json" --binary "$NEW"
done
python "$T/bf16_matrix.py" "$SM" "$OUT/$(basename "$SM")-vllm.json"
```

## Qwen3-0.6B labeled regression

The new worker retained all 320 complete responses from the
[residual comparison](../residual/README.md). The same 120 answers
were correct as on the archived vLLM control. Only MuxRT was rerun
for this labeled check. Timing printed by the residual audit belongs
to the earlier comparison.

```bash
for seed in 408024 20261216 190731 812249 7831037; do
    python "$T/client_burst.py" "$Q06" "$OUT/$seed.json" --seed "$seed" --stream --binary "$NEW"
done
python "$T/check_bf16_terminal.py" "$Q06" "$E/previous" "$E/ab" --residual "$E/../residual"
```
