# BF16 terminal projection on RTX 5060 Ti 16 GB

The Qwen3-4B CUDA worker at bc37e160 probes two projected rows for
BF16 single prompts of at least 512 tokens and paired prompts with at
least 288 tokens total. For single prompts this avoids selecting a
one-row reduction. For pairs the lower threshold extends the optimization
to chat. Both thresholds are heuristics. A mismatch at any of the three
sampled first-layer projections keeps full row counts. This sample cannot
guarantee bitwise identity on arbitrary inputs.

## Isolating the worker change

The same host ran the f98fcfe0 and bc37e160 workers in A/B/B/A order.
Each service used the auto-selected 36-layer layout. Each pass submitted
the eight chat pairs, then eight separate prompts of 511 to 960 tokens.
One warmup pass per service includes first-use checks. All 28 passes
matched the first tokens of the corresponding vLLM controls. The table
uses the median summed time over the 12 measured passes per build.
Time starts at first host acceptance and ends when the last row of the
request or pair produces its first token.

| Workload | Previous ms | New ms | Time saved |
|---|---:|---:|---:|
| Eight pairs | 421.480 | 419.116 | 0.56% |
| Eight singles | 1024.315 | 1006.572 | 1.73% |

These small gains apply to warm runs. New shapes can pay a comparison
cost even if they fall back. No weight, KV pool or reservation changes
were made.

## Matched engine controls

We reused archived [single](../bf16-cache-widths/README.md) and
[paired](../bf16-pair-cache/README.md) vLLM 0.35.0 measurements on
the same GPU. Both engines use the same unpruned BF16 checkpoint and
token IDs, greedy generation, 288 MiB BF16 KV with 16-token pages,
no prefix reuse, no speculation and 64 output tokens per timing request.
The single panel covers 16 mixed lengths. The paired panel uses 16 chat
prompts. The native worker reserves 11,293 MiB.

| BF16 median tokens/s | MuxRT | vLLM | Gain |
|---|---:|---:|---:|
| Single prefill | 5554.22 | 5215.44 | 6.50% |
| Single decode | 53.72 | 48.32 | 11.18% |
| Paired prefill | 5551.80 | 5435.62 | 2.14% |
| Paired decode | 105.91 | 96.41 | 9.86% |

All measured continuations matched, including the separately scored
384 MMLU-Pro choices and 32 short answers. Both engines scored 137/384
and 28/32. The paired rates use three trials. Single rates use two
native trials and three archived reference trials. The change targets
prefill only. Decode differences between engines include earlier work.

The same binary also ran the paired NVFP4 regression with its own
[matched checkpoint and FlashInfer controls](../recipe-pairs/README.md).
The quantized path is unchanged. Its 4,462 MiB plan measured 19,098.71
versus 15,025.55 prefill tokens/s and 240.41 versus 229.38 decode
tokens/s (+27.11% and +4.81%). Both engines scored 132/384 and 24/32,
with identical outputs. The two checkpoints have distinct tokenizer
file digests. The checker verifies each panel digest and shared input
token IDs. Accuracy parity is within each precision.

## Reproduction

Use the same host with the previous and candidate CUDA plugins in
separate install directories. The checker reads the archived trials and
the frozen plain choice panel.

```sh
python3 replays/benchmarks/native_stock/tail_replay.py "$BF" "$BASE" "$CANDIDATE" tails.json
python replays/benchmarks/native_stock/check_terminal.py "$BF" plain.json "$FP"
```
