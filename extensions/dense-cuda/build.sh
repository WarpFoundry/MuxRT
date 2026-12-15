#!/bin/sh
# Run from the repository root. PTX is JIT-compiled by the installed driver.
set -eu
out=${1:?expected plugin install directory}
src=extensions/dense-cuda
mkdir -p "$out"
set --
sdk=${MUXRT_CUBLAS_ROOT:-${CUDA_HOME:-/usr/local/cuda}}
if [ -f "$sdk/include/cublas_v2.h" ]; then
  set -- -DMUXRT_DENSE_CUBLAS -I"$sdk/include" -ldl
fi
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 -arch=compute_80 -code=compute_80 \
  --cudart static -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
  -Isrc/plugins/devices/cuda/native/include "$src/worker.cu" "$@" -o "$out/dense-worker"
for profile in qk-norm plain; do
  mkdir -p "$out/$profile"
  cp "$src/$profile/plugin.json" "$out/$profile/"
  ln -f "$out/dense-worker" "$out/$profile/worker"
done
rm "$out/dense-worker"
