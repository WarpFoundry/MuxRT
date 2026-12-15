# BF16 full reductions after grouped post-attention normalization

The [previous replay](../README.md) found the first different gate input
after attention. Commit bbbdf55b changes the reduction order at this site
in every layer of the optional full BF16 plan, for both prompt and decode
rows. It keeps the same model, weights, schedule, KV storage and
11,160 MiB resident grant. The default BF16 and NVFP4 paths retain their
post-attention reduction. Grouped native smoke tests passed for all three.

## Single request and staggered arrivals

The single-request control is the archived vLLM 0.35.0 full-reduction
run on the same RTX 5060 Ti. Both engines ran Qwen3-4B with BF16 weights
and KV, greedy decoding, no pruning, no speculation and no prefix reuse.
All 2,048 generated token IDs agreed for the 16 prompts in both orders.
The earlier worker matched 24 of 32 streams. The new worker matched 32.

| Tokens/s | MuxRT | vLLM | Gain |
|---|---:|---:|---:|
| Single prompt through first token | 5636.11 | 5127.85 | 9.91% |
| Single decode | 53.83 | 48.34 | 11.36% |
| Single client output | 51.40 | 46.26 | 11.11% |
| Incoming prompt during decode | 5170.44 | 4654.39 | 11.09% |
| Ongoing decode during arrival | 47.89 | 42.19 | 13.51% |

The paired 95% resampling intervals for the first three gains were
7.95–13.97%, 11.20–11.52% and 10.97–11.25%. These intervals cover
the prompt mix in one run. They exclude process-to-process variation.
Phase timestamps include different host costs as described in the
parent replay. Client time covers the entire request. The staggered
timing streams matched the full vLLM control. These relative rates measure
the engines on these workloads. They do not isolate the speed of RMSNorm.

## Quality limits

On each of two 64-item mixed panels, MuxRT and vLLM scored 28/32 short
and 26/32 lookup. All vLLM successes were retained. On each panel,
57/64 full continuations agreed. Exact answer scoring and identical
generation are separate checks. The original lookup panel repeats 16
items twice.

Relative to the previous MuxRT full worker, the independent panel lost
one correct answer. Both the new worker and vLLM returned 690 for
lookup/9, whose answer is 490. The previous worker returned 490. Across
48 distinct lookup prompts, repeated in both orders with unsplit, 128
and 320 token budgets, the same item was the only changed response.
All 288 responses were invariant across budgets and order within the
new worker. Keep this regression visible when evaluating new policies.

## Replay

Use the full descriptor setup in the [deployment instructions](../../../../sum/bfproj/deployed/README.md).
Run one GPU process at a time. Use the parent replay's vLLM commands
to refresh the external control. The checker reads the committed runs.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
mkdir -p "$work/holdout"
python3 "$T/prefill_slice.py" "$BF" "$full" "$work/bf16-serial.json" --serial --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$full" "$work/bf16-timing-final.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$full" "$work/bf16-quality-final.json" --staggered --mixed --slice-ms 0 --quality
python3 "$T/prefill_slice.py" "$BF" "$full" "$work/holdout/bf16-quality-final.json" --staggered --mixed --slice-ms 0 --holdout
python3 "$T/chunk_invariance.py" "$full" "$BF" "$work/full.json" --require-invariance
python3 -m tests.plugins.native_grouped "$full" "$BF"
python3 -m tests.plugins.native_grouped "$base" "$BF"
python3 -m tests.plugins.native_grouped "$base" "$FP"
python3 "$T/check_full_post.py" "$BF"
python3 -m unittest discover -s "$T" -p 'test_*.py'
```
