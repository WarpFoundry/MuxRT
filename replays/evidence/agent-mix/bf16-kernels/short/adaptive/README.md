# Adaptive short BF16 down projections

The [optional build](../../../../../../extensions/dense-cuda/README.md#optional-bf16-projection-tuning)
from 1bae577d ran on one RTX 5060 Ti with CUDA 13 and CUTLASS 4.5.0.
The full-reduction cuBLAS comparison covered 873 synthetic matrices,
three seeds per length from 32 through 128, for 3072 → 1024,
8192 → 2048 and 9728 → 2560. Every BF16 output bit and guard row
matched. The two smaller shapes used zero cuBLAS workspace. The
largest used 4 MiB. Real weights and activations can differ.

## Warm short prompts

Each service warmed up every length once. The numbers sum the median
time in milliseconds to a one-token response across six lengths
(32, 48, 64, 65, 96 and 128), with nine samples per length. The
one-time comparison and calibration costs are outside these medians.
A is the standard build from ec9dedcc. B includes adaptive selection.
All 570 generated IDs per process matched A on each model.

| Checkpoint | A | B | B | A | Time saved in each order |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 149.77 | 143.21 | 143.21 | 149.01 | 4.38%, 3.89% |
| Qwen3-0.6B | 27.82 | 26.75 | 28.81 | 26.75 | 3.83%, −7.71% |
| SmolLM2-1.7B-Instruct | 67.33 | 66.14 | 67.20 | 66.71 | 1.78%, −0.73% |

Only the 4B model improved at every eligible length in both orders.
Its individual decreases ranged from 2.25% to 6.90%. The 0.6B model
also varied by over 10% on an ineligible 16-token control. There is
no consistent improvement on either smaller model.

Use the [build instructions](../README.md#reproduction) and rerun
the same client with each checkpoint. To verify the archived data,
set E to this directory and T to replays/benchmarks/native_stock.

```sh
for name in Qwen3-0.6B SmolLM2-1.7B-Instruct Qwen3-4B; do
    gzip -dc "$E/$name.json.gz" > "$out/verify.json"
    python "$T/short_projection.py" "$out/verify.json"
done
```

A separate disposable negative-test build replaced the candidate
output with all-one bytes before comparison and failed if timing was
ever reached. On Qwen3-0.6B each of the six eligible lengths rejected
the candidate once. Two passes of ten lengths with 32 generated tokens
each retained all 640 control IDs. The fault was confined to a temporary
source copy.

## Qwen3-4B short answers at width two

The [32 short questions](tasks) from seed 408024 have 46 input tokens
each. With four active rows the shared opening now projects 184 rows,
outside this tile's range. We used two active rows on both engines
to exercise 92-row projections, keeping four 1024-token slots and
576 MiB of BF16 KV. This does not retest the older four-way result.
All six fresh services used the same unpruned BF16 checkpoint, full
reductions, greedy generation, 64 outputs per request, no speculation
and no prefix reuse. Both native builds used projection-cache-36.
Total resident memory can differ between engines.

| Run | Input tok/s | Subsequent tok/s | Mean first output ms | Correct |
|---|---:|---:|---:|---:|
| Standard | 3437.16 | 121.89 | 26.75 | 28 |
| Adaptive | 3510.77 | 122.00 | 26.19 | 28 |
| vLLM 0.35.0 | 2821.12 | 96.56 | 31.89 | 27 |
| vLLM 0.35.0 | 2604.91 | 96.46 | 33.16 | 27 |
| Adaptive | 3530.25 | 121.90 | 26.04 | 28 |
| Standard | 3441.90 | 122.23 | 26.71 | 28 |

The first window includes client delivery through the last first token.
One and three early vLLM decode tokens respectively arrived before that
boundary and are excluded from subsequent throughput. The adaptive
worker retained all 2048 native IDs and every vLLM success, adding
sort/2. This development set is too small for general accuracy claims.
Compared with the standard build the input rate rose 2.14% and 2.57%.
Decode changed by +0.08% and −0.27%. The larger differences from vLLM
compare entire engines and cannot be attributed to the tile.

```sh
python "$T/short_tasks.py" "$E/tasks" "$BF" --width 2 --require-gains
python "$T/short_tasks.py" "$out/fresh" "$BF" --width 2 --require-gains --stock "$CLI" --tile "$out/bin/muxrt"
```
