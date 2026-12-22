#!/bin/sh
# Run from the repository root. PTX is JIT-compiled by the installed driver.
set -eu
out=${1:?expected plugin install directory}
src=extensions/dense-cuda
mkdir -p "$out"
nvcc=${CUDA_HOME:-/usr/local/cuda}/bin/nvcc
set -- -gencode arch=compute_80,code=compute_80
# CUDA's FP4 conversion intrinsics require a family-specific target.
# Keep the portable PTX for other GPUs and older toolkits.
if "$nvcc" -arch=compute_120f -E -x cu /dev/null >/dev/null 2>&1; then
  set -- "$@" -DMUXRT_SM120_FP4 -gencode arch=compute_120f,code=compute_120f
fi
sdk=${MUXRT_CUBLAS_ROOT:-${CUDA_HOME:-/usr/local/cuda}}
if [ -f "$sdk/include/cublas_v2.h" ]; then
  if [ -n "${MUXRT_FLASHINFER_INCLUDE:-}" ]; then
    test -f "$MUXRT_FLASHINFER_INCLUDE/flashinfer/activation.cuh" || {
      echo "Missing FlashInfer headers in $MUXRT_FLASHINFER_INCLUDE" >&2
      exit 1
    }
    set -- "$@" -DMUXRT_FLASHINFER_ACTIVATION -I"$MUXRT_FLASHINFER_INCLUDE"
  fi
  if [ -n "${MUXRT_CUTLASS_ROOT:-}" ]; then
    test -f "$MUXRT_CUTLASS_ROOT/include/cutlass/gemm/device/gemm.h" || {
      echo "Missing CUTLASS headers in $MUXRT_CUTLASS_ROOT/include" >&2
      exit 1
    }
    set -- "$@" -DMUXRT_SHORT_BF16 -I"$MUXRT_CUTLASS_ROOT/include" -I"${CUDA_HOME:-/usr/local/cuda}/include/cccl"
  fi
  set -- "$@" -DMUXRT_DENSE_CUBLAS -I"$sdk/include" -ldl
fi
# Stabilize CUDA symbols across rebuilds with different temporary directories.
if "$nvcc" --frandom-seed=dense-worker -E -x cu /dev/null >/dev/null 2>&1; then
    set -- "$@" --frandom-seed=dense-worker
fi
"$nvcc" -std=c++17 --default-stream per-thread -O3 \
  --cudart static -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
  -Isrc/plugins/devices/cuda/native/include "$src/worker.cu" "$@" -o "$out/dense-worker"
strip --strip-debug "$out/dense-worker"
for profile in qk-norm plain qk-moe; do
  mkdir -p "$out/$profile"
  cp "$src/$profile/plugin.json" "$out/$profile/"
  ln -f "$out/dense-worker" "$out/$profile/worker"
done
rm "$out/dense-worker"
