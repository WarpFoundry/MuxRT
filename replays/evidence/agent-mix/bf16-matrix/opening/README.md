# Short BF16 opening with pair-shaped projections

The CUDA plugin publishes the same array-length rule across full
BF16 window plans. The host retains ticket order and grant ownership.
The worker owns per-request offsets, checks eligibility again and
keeps its existing fixed buffers. The two row-cache profiles can now
run three or four fresh short prompts together.

## Numerical control

The rejected prototype joined all rows in one GEMM. In the Qwen3-0.6B
sweep, group 14 (zero-based, four 32-token prompts) changed rows 0
and 3 from [16, 17] and [15, 73296] to [16, 15] and [20, 73296].
Both repetitions reproduced the change. The archived rejected run
is expected to fail the existing token check. Restoring the original
GEMM shapes while sharing the surrounding operations removed both
differences. This isolates the change to the projection calls but
does not identify a particular cuBLAS kernel or reduction tree.

The final worker reproduced all outputs across both orders for both
models, five groups per length, four requests and two generated tokens
per request. The lengths were 2, 8, 16, 32, 48, 64, 80, 96, 112, 128
and 129. The last length keeps the pair limit in both configurations.
The separate [document matrix](../README.md) matched all 15,360
generated tokens against the previous worker, including unaffected
shapes. Only 42 of its 240 requests used the new opening rule.
Neither check establishes accuracy against a reference engine.

## Trade-off on RTX 5060 Ti

The same installed worker ran pairs, expanded openings, expanded
openings, then pairs. At 64 input tokens the table gives median
milliseconds across five four-request bursts per run. The last first
token arrived sooner in both orders. Earlier rows waited longer.

| Model | Statistic | Pairs | Expanded | Expanded | Pairs |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | Last first token | 10.62 | 8.99 | 8.95 | 9.98 |
| Qwen3-0.6B | Mean first token | 8.17 | 8.96 | 8.91 | 7.52 |
| SmolLM2-1.7B | Last first token | 23.50 | 22.84 | 22.71 | 24.04 |
| SmolLM2-1.7B | Mean first token | 17.84 | 22.81 | 22.70 | 18.11 |

The separate document sweep used 64 generated tokens per request.
At 64 input tokens the prefill throughput changes from the preceding
worker were +28.6% and +17.7% for Qwen3-0.6B with three and four
active requests, and +10.8% and +4.5% for SmolLM2. Decode changes
ranged from −0.6% to +0.7%. This change targets batch prefill.

## Replay

Use the [matrix environment](../README.md) and set ROOT to the
installed tree for this worker. Repeat the native matrix command with
this CLI to collect fresh candidate receipts. To audit the archive,
run the matrix checker with the candidate directory and decompress the
opening trials before passing them to the original checker.

```sh
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix
python "$T/check_bf16_matrix.py" "$E" "$Q06" "$SM" --candidate "$E/opening"
for model in "$Q06" "$SM"; do
    gzip -dc "$E/opening/$(basename "$model").json.gz" > "$OUT/check.json"
    python "$T/shared_opening.py" "$OUT/check.json"
    python "$T/shared_opening.py" "$OUT/fresh-$(basename "$model").json" --model "$model" --binary "$ROOT/bin/muxrt"
done
for model in "$Q4" "$Q06" "$SM"; do
    python extensions/dense-cuda/tests/four.py "$ROOT" "$model"
done
```
