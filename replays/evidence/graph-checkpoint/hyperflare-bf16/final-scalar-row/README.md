# Final block prefill on SM120

On 24 December 2026 we measured two MuxRT workers on an RTX 5060 Ti
16 GiB with CUDA 13 and cuBLAS. The 5ea78f6a installation used the
a70c99fc worker before and the one-row change after. Both used 1,024
context, BF16 weights and KV, FP32 recurrence, full layer views, greedy
top-1, one session and no pruning, draft or prefix reuse.

The optimization applies when the last block has a scalar feed-forward
remainder with 2 to 15 rows. The last position is the only one used by
the classifier. All rows still populate the cache or advance recurrence.
The 2B matrix policy retains the previous execution path.

## Device time

We ran the Torch Export import in before, after, after, before order.
Each fresh process saw the same ten prompts clipped to 23 lengths. We
excluded the first two prompts at each length. We paired matching inputs
in adjacent processes, giving 16 comparisons per length. Each sample
covers prefill through greedy selection on the device stream. Host work
and token delivery are outside this interval.

| Qwen3.5 | Tokens | Before median (ms) | After median (ms) | Median paired change (ms) | Faster pairs |
|---|---:|---:|---:|---:|---:|
| 0.8B | 31 | 10.387 | 10.248 | −0.137 | 16/16 |
| 0.8B | 511 | 23.568 | 23.439 | −0.123 | 13/16 |
| 0.8B | 512 | 15.294 | 15.299 | +0.005 | 6/16 |
| 4B | 31 | 50.215 | 49.708 | −0.508 | 16/16 |
| 4B | 511 | 117.256 | 116.790 | −0.442 | 16/16 |
| 4B | 512 | 85.445 | 85.479 | +0.074 | 3/16 |

Of the 304 affected pairs per size, 286 were faster on 0.8B and 304
on 4B. At 512 tokens the dispatch did not change and the candidate was
slightly slower. See [0.8B](small/medians.json) and [4B](large/medians.json)
for every length. These measurements do not establish a gain against
another engine.

## Output checks and reproduction

The deployment used AxonMill 50111a6 paired checkpoints at capacity
1,024. The 0.8B export used defaults and 4B used graph rounding with
mixer-matrix tails. Rebuild the standard workers with CUDA 13 and
cuBLAS using the default architecture list. Install both worker entries
in isolated copies of the runtime and compare the hashes with
before.sha256 and after.sha256 in either results directory.

Run `bash check.sh` here to verify the archived samples, compute the
paired medians and compare each ONNX first token and log probability
with the original Torch Export recordings. Each model has 384 development
and 384 holdout samples in forward order. The archived answers match
exactly, so existing accuracy misses remain. The replay also checks
cache progress and greedy continuation in two slots against serial runs.

For a new measurement, prepare the two [question panels](../../../../benchmarks/decoder_panel/questions/).
Set BEFORE and AFTER to the installed executables, PAIR to the paired
export directory and PANELS to the input panel directory. Use a fresh
output path. Local reference storage requires stable checkpoint files.

```sh
timing=../../hyperflare-baseline/samples.json
bash bench.sh "$BEFORE" "$AFTER" "$PAIR/pt2" "$timing" "$OUT"
bash compare.sh "$OUT" >"$OUT/medians.json"
bash score.sh "$AFTER" "$PAIR/onnx" "$PANELS" >"$OUT/scores.json.gz"
export MUXRT_LOCAL_STORAGE=reference
"$AFTER" import "$PAIR/pt2" "$OUT/slots" --context-tokens 1024 --max-sessions 2
bash ../../../../../extensions/hybrid-cuda/check-fragments.sh "$AFTER" "$OUT/slots" "$timing" "$OUT/fragments.gz"
```
