#!/bin/sh
# Run at the repository root with the candidate build directory.
set -eu
d=${1:?candidate build}
src="$d/extensions/dense-cuda/full_window.cuh"
sed -n '/^\/\/ Reduce eight/,/^\/\/ The embedding and post-attention/p' "$src" | sed 's/void grouped_rms(/void candidate_rms(/' >"$d/candidate.cuh"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_120f,code=compute_120f \
    -DMUXRT_SM120_FP4 -DMUXRT_DENSE_CUBLAS -I"$MUXRT_CUBLAS_ROOT/include" \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include -Iextensions/dense-cuda -I"$d" \
    replays/benchmarks/native_stock/ten_warps.cu -ldl -o "$d/compare"
"$d/compare"
