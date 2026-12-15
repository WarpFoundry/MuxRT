#!/usr/bin/env bash
# Compare normalization and packing in one or two launches.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch=compute_80 -code=compute_80 -Isrc/plugins/devices/cuda/native/include \
    -Iextensions/dense-cuda -I"$tmp" "$(dirname "$0")/bench.cu" -o "$tmp/bench"
"$tmp/bench"
