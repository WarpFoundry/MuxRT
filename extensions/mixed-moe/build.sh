#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath -m "${1:?plugins}/mixed-moe")
cd "$(dirname "$0")/../.."
mkdir -p "$dest"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch="${MUXRT_CUDA_ARCH:-sm_120}" -Isrc/platform/native/include \
    -Isrc/plugins/llm/execution/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/mixed-moe/worker.cu -o "$dest/worker"
cp extensions/mixed-moe/plugin.json "$dest/"
