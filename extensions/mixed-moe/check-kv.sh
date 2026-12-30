#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -arch="${MUXRT_CUDA_ARCH:-sm_120a}" -Isrc/platform/native/include \
    extensions/mixed-moe/check-kv.cu -o "$tmp/check"
"$tmp/check"
