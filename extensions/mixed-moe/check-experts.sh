#!/usr/bin/env bash
# Native CUDA replay on the original checkpoint. No weight files are generated.
set -euo pipefail
flags=()
# CUDA 13 emits the hardware E2M1 pair conversion for the 120a image.
# Keep the original target for the separately validated gate experiment.
arch=${MUXRT_CUDA_ARCH:-sm_120a}
if [[ ${1:-} == --experimental-gate-replay ]];then
    shift
    arch=${MUXRT_CUDA_ARCH:-sm_120}
    [[ $arch == sm_120 ]] || { echo 'gate replay requires sm_120' >&2;exit 2; }
    flags+=(-DMUXRT_EXPERIMENTAL_GATE_REPLAY)
    echo 'Experimental BF16 gate replay uses an estimated rounding margin.' >&2
fi
[[ $# == 2 ]] || { echo "expected [--experimental-gate-replay] CHECKPOINT LAYOUT" >&2; exit 2; }
root=$(realpath -e "$1")
plan=$(realpath -e "$2")
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 "${flags[@]}" -O3 --default-stream per-thread \
    -arch="$arch" -Isrc/platform/native/include \
    extensions/mixed-moe/check-experts.cu -o "$tmp/check"
"$tmp/check" "$root" "$plan"
