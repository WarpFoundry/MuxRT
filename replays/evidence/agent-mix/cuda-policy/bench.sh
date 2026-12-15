#!/usr/bin/env bash
# Compare the original and planned launches on the active GPU.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch=compute_80 -code=compute_80 -Isrc/plugins/devices/cuda/native/include \
    "$(dirname "$0")/bench.cu" -o "$tmp/bench"
"$tmp/bench"
