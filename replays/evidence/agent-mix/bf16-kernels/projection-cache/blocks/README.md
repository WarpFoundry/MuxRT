# BF16 cached row launch sensitivity

On one RTX 5060 Ti, changing the thread count alone saved at most
1% of projection time in 34 of 43 cases relative to the worker's
existing block size (128 threads, 32 for four-row wide down). The
largest reductions for small, mha and wide were 4.05%, 4.76% and 0.14%.
This one sweep gives little support for adding per-worker timing
overhead. The fastest observed candidate is an optimistic estimate.

The columns are output rows, input channels, active rows, block threads,
differing BF16 elements, and median microseconds. Zero threads denotes
the 128-thread cached baseline for small and mha, and the original
uncached control for wide. The latter omits single-row down, which
uses a different reduction. All cached candidates reproduced their
controls bit for bit. Gate/up on wide uses a separate kernel and is
excluded. Six checkpoint layers are traversed per repetition with
synthetic activations. Small matrices can remain in L2.

Run from the repository root with CUDA 13 on SM120 and the three
unmodified BF16 checkpoint directories.

```sh
T=replays/benchmarks/native_stock
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120 \
    -Isrc/plugins/devices/cuda/native/include "$T/projection_rows.cu" -o "$OUT/rows"
python "$T/projection_weights.py" "$QWEN_06B" | "$OUT/rows" small
python "$T/projection_weights.py" "$SMOL_17B" | "$OUT/rows" mha
python "$T/projection_weights.py" "$QWEN_4B" | "$OUT/rows" wide
```
