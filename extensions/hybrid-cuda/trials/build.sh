#!/usr/bin/env bash
# Build a separate SM120 test plugin directory from the current checkout.
set -euo pipefail
out=${1:?new test plugin directory}
mkdir "$out"
out=$(realpath "$out")
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$here/../../.."
cuda=${CUDA_HOME:-/usr/local/cuda}
sdk=${MUXRT_CUBLAS_ROOT:-$cuda}
[[ -f "$sdk/include/cublas_v2.h" ]] || { echo "missing cuBLAS headers" >&2; exit 1; }
export MUXRT_HYBRID_ARCH=sm_120
"$cuda/bin/nvcc" -arch=sm_120 -std=c++17 -O3 -DMUXRT_TRIAL_PREFILL "$here/check.cu" -o "$work/check"
"$work/check"
"$cuda/bin/nvcc" -arch=sm_120 -std=c++17 -O3 -DMUXRT_TRIAL_PREFILL -DMUXRT_HYBRID_CUBLAS \
    -I"$sdk/include" -Isrc/plugins/devices/cuda/native/include -Isrc/platform/native/include \
    "$here/../check-tiles.cu" -ldl -o "$work/tiles"
LD_LIBRARY_PATH="$sdk/lib:$sdk/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$work/tiles"
bash extensions/hybrid-cuda/build.sh "$out" --trial-prefill
nm -C "$out/gated-blocks/worker" >"$work/symbols"
for partial in false true; do
    grep -Fq "hybrid::chunk::run<128, $partial>" "$work/symbols" || {
        echo "trial worker is missing the blocked recurrence (partial=$partial)" >&2
        exit 1
    }
done
