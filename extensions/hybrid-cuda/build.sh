#!/bin/sh
set -eu
dest=${1:?plugins}/hybrid
blocks=$1/gated-blocks
sdk=${MUXRT_CUBLAS_ROOT:-${CUDA_HOME:-/usr/local/cuda}}
set --
if [ -f "$sdk/include/cublas_v2.h" ]; then
    set -- -DMUXRT_HYBRID_CUBLAS -I"$sdk/include" -ldl
fi
mkdir -p "$dest"
cp extensions/hybrid-cuda/plugin.json "$dest/"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch="${MUXRT_HYBRID_ARCH:-compute_80}" --cudart static \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include extensions/hybrid-cuda/worker.cu "$@" -o "$dest/worker"
mkdir -p "$blocks"
cp extensions/hybrid-cuda/blocks.json "$blocks/plugin.json"
ln -f "$dest/worker" "$blocks/worker"
