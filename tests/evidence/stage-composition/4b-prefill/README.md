# Archived Qwen3.5-4B model-worker panels

The complete 96-prompt and 24-trajectory prefill panel used the original 4B instruction checkpoint, original full-width packed BF16 and pruned INT8 weights, 96-token chunks, 9500 MiB of weight residency and the archived scorer from the evaluation bank at cc2ef49c. The base regenerated its teacher. The variants used the original teacher to observe its top 128 tokens, residual mass and gold token log probability. The regenerated teacher and both variant observation streams matched their original uncompressed files byte for byte. The panel covers 4,749 scored token positions per arm. The model and runtime sources were loaded from the current external package checkout at 45e4c0f and MuxRT. Each process occupied the GPU separately.

| Worker and weights | Archived / current prefill (s) | Archived / current warm 12-token request (ms) | Fidelity score |
| --- | ---: | ---: | ---: |
| BF16 base | 124.80 / 123.83 | 320.91 / 317.88 | 100 |
| Full-width packed BF16 | 122.08 / 115.95 | 323.57 / 322.55 | 100 |
| Pruned INT8 | 120.65 / 116.15 | 308.79 / 306.60 | 43.11 |

Prefill sums synchronized model forward calls for all 120 rows. The generation column is a separate direct model-worker test using a fixed chat template, one initial request and the median of three warm requests. It includes rendering, prefill and ordinary greedy decode. Each arm produced the exact archived text and token sequence in all four requests. The fidelity score for INT8 is relative to the BF16 teacher. Agreement with the archived INT8 stream preserves its earlier quality loss.

To reproduce, use the original rendered panels and the score.py from the evaluation-bank revision above. The original model checkout and its operator library must be installed. From the repository root run the following commands. Use a fresh output directory per arm. The base takes no optional flags, and each variant takes both the frozen teacher and its own variant directory.

```bash
tests/benchmarks/stage_composition/historical_prefill.sh "$MODEL_CHECKOUT" "$MODEL_PYTHON" "$WEIGHTS" "$BANK" "$FLAT" "$AGENT" "$OUT"
tests/benchmarks/stage_composition/historical_prefill.sh "$MODEL_CHECKOUT" "$MODEL_PYTHON" "$WEIGHTS" "$BANK" "$FLAT" "$AGENT" "$VARIANT_OUT" --teacher tests/evidence/4b/teacher.jsonl.gz --variant "$VARIANT"
MUXRT_ROOT="$PWD" "$MODEL_PYTHON" "$MODEL_CHECKOUT/tools/generation_latency.py" "$WEIGHTS" --variant "$VARIANT"
```

[Original teacher, observations and measurements](../../4b) · [Per-arm comparisons and stream digests](summary.json) · [All current row timings and generation results](reports.json.gz)

The separate 19-prompt and three-trajectory gate also reproduced all 640 scored positions in each original observation stream, including the independent INT8-only and prune-only variants. Four of five prefill totals were lower in this replay. BF16 base measured 9.467 seconds against 9.454 seconds. The original full-panel results above use their own corpus and timing. [Gate comparisons](gate/summary.json) · [All gate measurements](gate/reports.json.gz)
