# Packed BF16 MHA64 prefill

On one RTX 5060 Ti (driver 595.112.07), worker B from 7bc366b5
combines up to four causal ranges in a single grid. Worker A used
the preceding separate launches. Both used the same 11249256 host,
the original SmolLM2-1.7B-Instruct checkpoint, full BF16 reduction,
pair CPU placement, width four and a 5328 MiB cap. The resolver
selected the base layout in all four runs without calibration.
The first A run overlapped CPU compilation of B. No two GPU runs
overlapped. The measured phase follows a warmup.

| Run | Prompt tokens/s | Decode tokens/s | Overall tokens/s | Peak MiB |
|---|---:|---:|---:|---:|
| A | 12176.95 | 429.28 | 420.46 | 4462 |
| B | 12270.58 | 429.13 | 420.66 | 4462 |
| B | 12205.61 | 430.10 | 421.46 | 4462 |
| A | 12015.25 | 427.03 | 418.52 | 4462 |

Pooling counts and times gives +1.18% input, +0.34% decode and
+0.37% overall. All output IDs matched. Decode was unchanged in
the implementation and its small difference may be noise. The sample
cannot establish a stable speedup or a margin over an external engine.
The memory peak is sampled and can miss short transients.

To check the archived client runs from the repository root, set MODEL
to the unchanged checkpoint directory and run

```sh
python replays/benchmarks/native_stock/check_native_burst.py \
  replays/evidence/agent-mix/bf16-matrix/alternate/packed-mha \
  "$MODEL" extensions/dense-cuda/plain/plugin.json --budget 5328 --seed 20261218
```

The [CUDA events](cuda-events.txt) cover the attention operation alone.
Each line uses lengths starting at the listed maximum and decreasing
by five per request, with a seven-token prefix and shuffled KV pages.
The test compares all output bits against separate one-warp launches,
checks tail guards and rejects duplicated ends. Timings compare two
100-iteration intervals per implementation in ABBA order after ten
warmups each, using the device SM count in both arms.

```sh
nvcc -O3 -std=c++17 -arch=sm_120 --default-stream per-thread \
  -Isrc/plugins/devices/cuda/native/include -Isrc/platform/native/include \
  -Isrc/plugins/llm/execution/native/include extensions/dense-cuda/tests/mha64.cu \
  -o /tmp/muxrt-mha64
MUXRT_BENCH_MHA=1 /tmp/muxrt-mha64
```
