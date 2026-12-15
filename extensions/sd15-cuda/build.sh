#!/bin/sh
set -eu
out=${1:?expected plugin root}/sd15
mkdir -p "$out"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -arch=compute_80 -code=compute_80 \
  --cudart static -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  extensions/sd15-cuda/worker.cu -o "$out/worker"
cp extensions/sd15-cuda/plugin.json "$out/"
