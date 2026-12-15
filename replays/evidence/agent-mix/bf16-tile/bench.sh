#!/usr/bin/env bash
# Compare the current BF16 projection with the previous release in one process.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
  echo '#include <mma.h>'
  echo 'namespace dense {'
  git show 51c037aa:extensions/dense-cuda/prefill.cuh |
      sed -n '/^template<bool Correct>/,$p' | sed 's/void prefill(/void previous(/'
} > "$tmp/previous.cuh"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch=compute_80 -code=compute_80 -Isrc/plugins/devices/cuda/native/include \
    -Iextensions/dense-cuda -I"$tmp" "$(dirname "$0")/bench.cu" -o "$tmp/bench"
"$tmp/bench"
