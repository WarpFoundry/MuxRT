#!/bin/sh
set -eu
out=${1:?expected plugin root}/omni
mkdir -p "$out"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
  -arch=compute_80 -code=compute_80 --cudart static -Isrc/platform/native/include \
  -Isrc/plugins/llm/execution/native/include -Isrc/plugins/devices/cuda/native/include \
  extensions/omni-cuda/worker.cu -o "$out/worker"
cp extensions/omni-cuda/plugin.json "$out/"
