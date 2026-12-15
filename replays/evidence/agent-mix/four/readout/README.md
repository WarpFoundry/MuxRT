# Sharing four normalized vectors across vocabulary rows

Each warp loads a 256-channel slice from each of four inputs once
and reuses it for two adjacent vocabulary rows. Per-logit FP32
accumulation, warp reductions, BF16 rounding and greedy selection are
unchanged. This applies to four independent decode rows on the
2560-channel full-window plan. It needs no additional resident buffer.

The CUDA fixture compared all 607744 output values using the BF16
Qwen3-4B embedding matrix and four synthetic normalized inputs.
All outputs agreed bit for bit. Median time for one launch went from
1528.560 to 1405.248 microseconds on RTX 5060 Ti. CUDA events cover
eight launches per measurement, alternating order with three warmup
and thirteen measured pairs. The small readout test also checks an
odd vocabulary size and uncompressed exception tiles.

## Service comparison

Reuse the [four-request workload](../README.md) and its timing
boundaries. The BF16 candidate ran first. The NVFP4 comparisons then
ran in the order shown with the same 5897 MiB reservation. Each process
warmed one burst and measured 16. The final stock vLLM 0.35.0 run
used the normal autotuning settings and a private copy of the
[Stream-K experiment](../stream/README.md) control cache. No changes
to the model, pruning, precision or speculation between engines.

| Precision | Run | Prefill tok/s | Decode tok/s | Client output tok/s | Correct /64 |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | New | 5975.70 | 193.78 | 165.47 | 56 |
| NVFP4 | Old A | 24013.85 | 466.49 | 423.83 | 31 |
| NVFP4 | New A | 24352.76 | 472.78 | 431.02 | 31 |
| NVFP4 | New B | 23963.48 | 474.67 | 429.97 | 31 |
| NVFP4 | Old B | 23692.01 | 465.42 | 421.80 | 31 |
| NVFP4 | Fresh vLLM | 21769.44 | 464.07 | 420.79 | 32 |

All native runs had 1008 four-way decode steps. The three new
runs preserved all 12288 archived native token IDs. NVFP4 decode
improved 1.35% and 1.99% over the previous worker. Relative to
the fresh vLLM run, decode improved 1.88% and 2.28% but missed
lookup/25. Both original vLLM controls are retained in the audit.
The union of missing successes still includes lookup/29 and lookup/31.
The BF16 candidate retained all successes from both archived controls.
This change targets decode. Prefill differences between native runs
include variation in arrival grouping. Two repeats on a single GPU
do not establish a general advantage.

## Verification

Use the same checkpoint paths and plugin profile as the parent panel.
The byte offset below applies only to the pinned BF16 checkpoint.
The audit deliberately returns nonzero while per-item retention fails.

```sh
T=replays/benchmarks/native_stock
nvcc -O3 -std=c++17 -arch=sm_120 -Isrc/plugins/devices/cuda/native/include \
    -Iextensions/dense-cuda "$T/four_readout.cu" -o "$TMP/four_readout"
"$TMP/four_readout" "$BF/model-00001-of-00003.safetensors" 20008
PYTHONPATH="$PWD/$T" python "$T/check_four_readout.py" "$BF" "$FP"
```
