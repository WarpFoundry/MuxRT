# BF16 post-attention normalization on RTX 5060 Ti

The [answer comparison](../README.md) uses vLLM 0.35.0 AsyncLLM. On
lookup/20 of seed 51798421 the asynchronous service emitted ID 15
(`0`) while the synchronous LLM entry emitted ID 20 (`5`). Both used
the same 463 input IDs, four slots, 1024 tokens per slot, BF16 weights
and KV, full reductions, greedy selection, no speculation or prefix reuse.
Each repeated its first choice before and after enabling capture. The
synchronous run serves only as a numerical control.

## First three layers

Each stage received the reference projection inputs or outputs. For
Qwen3-4B the probe also reran the four projections per layer with the
native full-reduction GEMM wrapper and 4 MiB workspace. This isolates
local differences without propagating all earlier errors. The counts
below are BF16 elements differing after the attention output projection,
residual addition and RMSNorm. All other boundaries matched, including
input normalization, QKV, Q/K after rotation, V, causal attention,
output projection, gate/up, activation and down projection.

| Reference | Native post-attention reduction | Layer 0 | Layer 1 | Layer 2 |
|---|---|---:|---:|---:|
| AsyncLLM | Default, 512 threads | 14 | 5 | 5 |
| AsyncLLM | Three stripes, 256 threads | 0 | 0 | 0 |
| LLM | Default, 512 threads | 0 | 0 | 0 |
| LLM | Three stripes, 256 threads | 14 | 5 | 10 |

The first observed difference is the post-attention normalization of
layer zero. The results do not prove equivalence through all 36 layers.
The original Qwen3-0.6B synchronous probe at seed 408024, lookup/7
also retained its seven matching boundaries on all three layers.

## Free generation

Two isolated builds changed only the wide BF16 post-attention path.
One reused the existing 256-thread reduction. The second used compensated
FP32 summation and reciprocal-root refinement with 320 threads. Each
ran once per panel with the same 64-output four-way streaming client.
The reference union includes successful answers from both orders of the
[historical panel](../../../four/refresh/shared-client/README.md) or
the [new panel](../README.md), for both vLLM and MuxRT.

| Seed | Variant | Correct / 64 | Missing from vLLM | Missing from union |
|---|---|---:|---|---|
| 408024 | Three stripes | 55 | None | lookup/3 |
| 51798421 | Three stripes | 56 | None | None |
| 408024 | Compensated | 53 | add/3 | add/3, lookup/3, sort/2 |
| 51798421 | Compensated | 55 | lookup/20 | lookup/20 |

The striped version fixed the leading zero and retained every vLLM
success, but lost an earlier native success. Neither candidate replaces
the default. The two panels are development controls. No throughput
claim follows from these single-order runs.

## Reproduction

Use the CUDA 13 environment from the [small-model replay](../../residual/README.md).
Run from the repository root. Boundary checks exit 1 on any differing
element. The final audit exits 1 if neither candidate retains both unions.

```sh
T=replays/benchmarks/native_stock
D=$(mktemp -d)
export PYTHONPATH="$PWD/$T"
mkdir "$D/async" "$D/sync" "$D/small"
nvcc --shared -Xcompiler=-fPIC -std=c++17 -arch=sm_120 -O3 -DMUXRT_DENSE_CUBLAS \
  --default-stream per-thread -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
  -Isrc/plugins/devices/cuda/native/include -Iextensions/dense-cuda -I"$MUXRT_CUBLAS_ROOT/include" \
  "$T/bf16_boundary.cu" -o "$D/replay.so"
python "$T/bf16_boundary.py" "$BF" "$D/async" --seed 51798421 --lookup 20 --asynchronous
python "$T/bf16_boundary.py" "$BF" "$D/sync" --seed 51798421 --lookup 20
python "$T/bf16_boundary.py" "$Q06" "$D/small"
python "$T/check_bf16_boundary.py" "$Q06" "$D/small" "$D/replay.so"
python "$T/check_bf16_boundary.py" "$BF" "$D/async" "$D/replay.so" --striped
python "$T/check_bf16_boundary.py" "$BF" "$D/sync" "$D/replay.so"
python "$T/check_bf16_boundary.py" "$BF" "$D/async" "$D/replay.so"
python "$T/check_bf16_boundary.py" "$BF" "$D/sync" "$D/replay.so" --striped
for name in striped compensated; do
    python "$T/post_reduction.py" "$CLI" "$D/$name" --build "$name"
    for seed in 408024 51798421; do
        python "$T/client_burst.py" "$BF" "$D/$name-$seed.json" --stream --seed "$seed" --binary "$D/$name/bin/muxrt"
    done
done
python "$T/post_reduction.py" "$BF" "$D"
python "$T/post_reduction.py" "$BF" replays/evidence/agent-mix/bf16-matrix/answer-context/reductions
```
