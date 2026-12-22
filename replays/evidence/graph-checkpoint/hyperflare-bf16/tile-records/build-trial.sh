#!/usr/bin/env bash
# Run from the MuxRT root. Build only into a new directory.
set -euo pipefail
out=${1:?new plugins directory}
mkdir "$out"
out=$(realpath "$out")
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
h=extensions/hybrid-cuda
git archive aa04f4ea "$h" src/platform/native/include src/plugins/llm/execution/native/include \
    src/plugins/devices/cuda/native/include | tar -xC "$work"
cd "$work"
git apply "$here/../chunk-policy/isolated.diff"
git apply "$here/../chunk-policy/overlap.diff"
cp "$h/chunk.cuh" "$work/initial.cuh"
git apply "$here/controls.diff"
git apply "$here/fragments.diff"
export MUXRT_HYBRID_ARCH=sm_120
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_120 -std=c++17 -O3 -I"$h" -I"$work" \
    "$here/check-layout.cu" -o "$work/check-layout"
"$work/check-layout"
bash "$h/build.sh" "$out"
