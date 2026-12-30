#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch="${MUXRT_CUDA_ARCH:-sm_120a}" -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include extensions/mixed-moe/check-partials.cu -o "$tmp/check"
"$tmp/check"
