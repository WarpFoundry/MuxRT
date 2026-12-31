#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -DMUXRT_EXPERIMENTAL_MATRIX -DMUXRT_UNIFORM_MATRIX -std=c++17 --default-stream per-thread -O3 \
    -gencode arch=compute_120a,code=sm_120a -Isrc/plugins/llm/execution/native/include \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include extensions/mixed-moe/check-fanout.cu -o "$tmp/check"
"$tmp/check"
