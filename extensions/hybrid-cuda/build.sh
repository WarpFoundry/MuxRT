#!/bin/sh
set -eu
dest=${1:?plugins}/hybrid
mkdir -p "$dest"
cp extensions/hybrid-cuda/plugin.json "$dest/"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch="${MUXRT_HYBRID_ARCH:-compute_80}" --cudart static \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include extensions/hybrid-cuda/worker.cu -o "$dest/worker"
