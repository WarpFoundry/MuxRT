#!/bin/sh
set -eu
out=${1:?expected plugin root}/whisper
mkdir -p "$out"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 -arch=compute_80 -code=compute_80 \
  --cudart static -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  extensions/whisper-cuda/worker.cu -o "$out/worker"
cp extensions/whisper-cuda/plugin.json "$out/"
