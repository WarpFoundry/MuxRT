#!/bin/sh
set -eu
out=${1:?expected plugin root}/ddpm
mkdir -p "$out"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -arch=compute_80 -code=compute_80 \
  --cudart static -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  extensions/ddpm-cuda/worker.cu -o "$out/worker"
cp "${2:-extensions/ddpm-cuda/plugin.json}" "$out/plugin.json"
