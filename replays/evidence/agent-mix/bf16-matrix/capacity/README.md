# BF16 projection capacity on RTX 5060 Ti

The [streaming trace](../activity/README.md) identified GEMM and gate/up
decoding as the largest contributors to the first and later token windows.
These isolated measurements use the same CUDA device and production math
entry points. They estimate sustained rates on specific workloads.
They do not measure peak FLOPs, physical DRAM traffic or SM utilization.

## Decode

Each CUDA event spans a sweep of all 36 gate/up matrices from the original
Qwen3-4B checkpoint. The scan reads 3.59 GB in contiguous 16-byte loads and
writes one checksum per warp. The production decode kernels read the packed
lossless cache and use raw BF16 for the fourth word on exceptional tiles.
299985 of 7004160 tiles fell back (4.28%). The useful weight payload per
layer is 76.56 MB, including four flag bytes per tile and 128 additional
bytes per exceptional tile. The scan reads 99.61 MB per layer. Each working
set exceeds the reported 32 MiB L2. Cache and transaction effects, vector
inputs and output writes are excluded from useful-byte rates.

| Operation | Median µs per layer in run 1 / 2 | Useful GB/s in run 1 / 2 |
|---|---:|---:|
| Raw scan | 235.98 / 236.07 | 422.14 / 421.96 |
| One input, 128 threads | 192.37 / 192.31 | 397.97 / 398.09 |
| Four inputs, 128 threads | 192.75 / 192.82 | 397.18 / 397.04 |
| Four inputs, 64 threads | 192.85 / 192.71 | 396.97 / 397.26 |
| Four inputs, 256 threads | 259.94 / 259.98 | 294.51 / 294.47 |

Keep 128 threads. The 64-thread advantage changes sign and the 256-thread
launch loses over 30% in time at width four. The four-input sweep takes
6.94 ms compared with 7.04 ms attributed to that kernel in the service.
All 32, 64 and 256 thread variants matched the 128-thread BF16 output bits
for all 36 layers, one seeded activation fixture and both widths. This
checks launch equivalence only.

## Prefill

The matrix sweep uses initialized weight slices as synthetic operands and
fixed seeded activations. Only the gate/up shape uses its corresponding
weights. Each event rotates through eight matrices or 36 for small shapes.
The 4B shapes use 4 MiB workspace. The smaller model shapes use zero
workspace as in the full-reduction row cache plans. Each multiply-add
counts as two operations. The 4096 square reference reached 50.62 and
50.43 TFLOP/s across the two processes.

| Qwen3-4B projection | 128 inputs TFLOP/s | 512 inputs TFLOP/s | 1024 inputs TFLOP/s |
|---|---:|---:|---:|
| QKV | 40.91 / 40.93 | 49.03 / 49.00 | 50.56 / 50.56 |
| Attention output | 35.08 / 35.18 | 50.05 / 50.05 | 50.40 / 50.39 |
| Gate/up | 46.59 / 46.61 | 50.66 / 50.64 | 50.91 / 50.91 |
| Down | 32.22 / 32.26 | 50.53 / 50.53 | 50.61 / 50.51 |

The largest relative gap is at 128 inputs on the 9728 to 2560 down
projection. The [optional short tile](../../bf16-kernels/short/README.md)
already targets this region. Its gain needs a separate accuracy and
service check before making it a default. At 1024 inputs, the four
projection rates are close to the square reference. That comparison
does not exclude gains from reducing work elsewhere in the pipeline.

## Reproduction

Use CUDA 13 and the same cuBLAS library as the installed dense worker.
The two text receipts retain eight passes each. The checker excludes the
first pass and reports medians of seven per process. It verifies all
shape keys, fallback counts, launch comparisons and the SHA-256 of the
concatenated gate and up tensors. No weights leave the local machine.

```sh
T=replays/benchmarks/native_stock
D=$(mktemp -d)
export LD_LIBRARY_PATH="$MUXRT_CUBLAS_ROOT/lib:$LD_LIBRARY_PATH"
nvcc -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120f,code=compute_120f \
  -I"$MUXRT_CUBLAS_ROOT/include" -Isrc/plugins/devices/cuda/native/include \
  "$T/bf16_capacity.cu" -ldl -o "$D/probe"
for run in first second; do
  python "$T/bf16_capacity.py" "$BF" "$D/probe" > "$D/$run.txt"
done
python "$T/check_bf16_capacity.py" "$D" "$BF"
python "$T/check_bf16_capacity.py" replays/evidence/agent-mix/bf16-matrix/capacity "$BF"
```
