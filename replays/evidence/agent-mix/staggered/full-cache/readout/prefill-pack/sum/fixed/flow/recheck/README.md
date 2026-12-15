# Sparse compensation in the first five NVFP4 down projections

The [layer sweep](../README.md) found 113 of 115 first-token transitions
in blocks 0 through 4. We used those blocks in this follow-up, so these
panels are diagnostic. Both arms run Qwen3-4B-NVFP4 on the RTX 5060 Ti.
Each prompt runs alone and ends at the first chat stop or 64 tokens.
The unmodified arm reproduces all 128 archived production responses
through their first stop. The original panel repeats 16 inventory tasks.

## Calculation

For each down projection the worker packs the gated activation once.
It compares production and 128-row tiled GEMMs on the exact same bytes.
Only unequal BF16 words trigger recomputation. Each 16-channel dot uses
E2M1 values multiplied by two and E4M3 scales multiplied by 512. The
signed group dot has magnitude at most 2304. Multiplying by both scales
requires at most 2304 times 15 times 15 significant integer units and
a power of two. This fits exactly in FP32.

The experimental correction sums groups in FP32 with a retained error
term, applies the checkpoint alpha and resolves BF16 midpoint ties with
the remaining signed error. The control logs that result. The candidate
writes it back before the residual and next QKV normalization. All
later blocks see the resulting trajectory. Decode stays unchanged.

An independent signed 64-bit sum is recorded for offline verification
only. Its magnitude is bounded by 9728 times 12 squared times 229376
squared, below 2^57. The offline checker reads alpha from the checkpoint
scales, multiplies by its integer significand, removes the 2^20 fixed
point factor and rounds directly to nearest BF16 with ties to even.

| Trajectory | Unequal words | Production exact | Tiled exact | Corrected exact |
|---|---:|---:|---:|---:|
| Unmodified | 74,824 | 28,778 | 45,844 | 74,824 |
| Corrections applied | 75,809 | 28,844 | 46,710 | 75,809 |

These counts exclude positions where both algorithms agree. Shared
errors at those positions would be invisible to this check.

## Answer retention

| Panel | Production short | Trial short | Production inventory | Trial inventory |
|---|---:|---:|---:|---:|
| Original | 24/32 | 24/32 | 4/32 | 8/32 |
| Independent | 24/32 | 25/32 | 14/32 | 12/32 |

The trial lost add/1 on the original panel and lookup/7, lookup/9,
lookup/20 and lookup/23 on the independent panel. Across both panels
it recovered only one of the six previously missed vLLM items (5).
The trial fails answer retention. It performs two GEMMs, device
synchronizations and logging and is excluded from speed comparisons.

## Reference conversion

The [previous live observer](../../../README.md) uses separate FP64
decoding of packed values on eight 751-token requests. In PyTorch
2.14.0+cu130 the ordinary conversion of the observed FP64 values to
BF16 behaved like narrowing to FP32 first. The updated observer checks
which side of a BF16 midpoint the FP64 value was on before narrowing.
CPU and CUDA tests cover both signs, every adjacent finite magnitude
pair, each midpoint and the neighbouring FP64 values.

We repeated the earlier live comparison with its original worker
and library. On the unchanged trajectory 12 of 1,567 reference words
changed. The production result now matches 529, the alternative 1,029,
and neither matches nine. All live GEMM outputs and generated tokens
were unchanged. The old and tiled comparisons select different sparse
coordinates. At the 979 common positions in the first five layers the
direct conversion agrees with the integer reference throughout.

## Reproduction

Use the [earlier live setup](../../../README.md) for the original PROBE
CLI and DOWN shared library. Use BIN for the standard CLI and FP for
the public checkpoint. Run GPU commands separately.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/down_reduction.py" "$BIN" "$work/trial" --tile-rows --recheck
python3 "$T/down_recheck.py" "$work/trial/bin/muxrt" "$FP" "$work/run.json"
"$VLLM_PY" "$T/test_projection_rounding.py"
"$VLLM_PY" "$T/live_projection.py" "$PROBE" "$work/direct.json" --model "$FP" --down-library "$DOWN"
python3 "$T/check_down_recheck.py" "$FP"
```

The last command reads committed receipts and returns nonzero on the
observed answer losses after verifying both references.
