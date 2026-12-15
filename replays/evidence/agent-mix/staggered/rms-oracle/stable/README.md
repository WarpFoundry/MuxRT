# Compensated NVFP4 normalization

The private worker uses a 320-thread block for each 2,560-channel row.
Each lane processes eight elements and retains the rounding residual
of each square. A pairwise reduction adds the larger leading component
first, carries the discarded low components across warps, and applies
the correction when evaluating the reciprocal root. The final product
preserves the sign of zero through BF16 and E2M1 packing. All arithmetic
in this candidate uses FP32 or the original lower-precision types.

## Local accuracy

The [probe](../README.md) compares three stages on the same live residual
before that layer can influence later tokens. The alternative has no
effect on live generation in this measurement. Only the reference uses
FP64. One row contains 2,560 elements and 160 scale groups.

| Site | Rows | Base BF16 / code / scale differences | Compensated differences |
|---|---:|---:|---:|
| Input RMSNorm | 694008 | 23841 / 272 / 27 | 0 / 0 / 0 |
| Post-attention RMSNorm | 674899 | 16991 / 463 / 78 | 0 / 0 / 0 |

These comparisons cover 28 single prefill requests over all 36 layers.
They exclude the final vocabulary readout. This verifies rounding on
those rows only. All paths use the same packer. The check cannot detect
an error shared by all implementations of packing.

## Generation

The separate trial worker applies the correction at both sites in
prefill and decode. It keeps the original cache layout, residual
boundaries, model weights and scale parameters. The timing replay
matched both token streams of default vLLM on all five pairs. The
median incoming TTFT was 49.85 ms (19257 input tokens/s) and the active
stream generated 118.28 tokens/s. The [archived vLLM default](../../README.md)
measured 57.42 ms and 106.32 tokens/s. The deployed worker measured
51.01 ms and 117.96 tokens/s in its [previous run](../../full-cache/README.md).
These are single-service medians measured at different times. They do
not establish a small speedup over the deployed worker.

## Answer retention

| Panel | Deployed short / 32 | Trial short / 32 | Deployed lookup / 32 | Trial lookup / 32 |
|---|---:|---:|---:|---:|
| Calibration | 24 | 24 | 4 | 6 |
| [Independent](../holdout/README.md) | 24 | 25 | 14 | 16 |

On independent prompts the trial gained add/3 and lookups 5, 8, 15
and 22 against production, but lost lookups 7 and 20. Against the
union of all six controls, it also missed independent lookups 2 and 27.
Calibration misses were add/6 and warehouses 5 and 25. The two lookup
panels use different identifiers. The original prompts identify
warehouses and the independent prompts identify test positions.

The candidate was defined before scoring it on these independent
prompts. These prompts are now visible for future experiments.
The strict per-item check fails, so this remains a benchmark-only kernel.

## Reproduction

Use the same NVFP4 recipe, CLI and CUDA environment as the parent
probe. The first command builds a temporary observer. The second
writes a private trial worker to a new directory. Each generation
command runs the trial alone. The checker reads the committed evidence
and supports `--require-parity` for the strict item gate.

```bash
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/rms_oracle.py" "$FP" "$BIN" "$work/oracle.json" --stable
python3 "$T/rms_oracle.py" "$FP" "$BIN" "$work/trial" --stable-worker
for task in timing quality holdout; do
  flags=()
  if [ "$task" != timing ]; then flags+=("--$task"); fi
  python3 "$T/prefill_slice.py" "$FP" "$work/trial/bin/muxrt" "$work/$task.json" --staggered --mixed --slice-ms 0 "${flags[@]}"
done
python3 "$T/check_rms_stable.py" "$FP"
```
