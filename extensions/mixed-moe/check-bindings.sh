#!/usr/bin/env bash
# Verify routed projections against the original checkpoint after cache promotions.
set -euo pipefail
[[ $# == 2 ]] || { echo "expected MODEL LAYOUT" >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
cd "$(dirname "$0")/../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
verify(){
    bash "$e/verify-input.sh" "$model" |cmp - "$e/first-mix/verified.txt"
    [[ $(sha256sum <"$layout" |cut -d' ' -f1) == fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb ]]
}
verify
jq --slurpfile plan "$e/pinned-preload/plan.json" '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256)) |
    .compute_mode="uniform-matrix"' "$mm/plugin.json" >"$g/plugin.json"
grep '  plugin.json$' "$e/mapped-promotion/native.sha256" | (cd "$g"; sha256sum -c - >&2)
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX -gencode arch=compute_120a,code=sm_120a \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    "$mm/check-bindings.cu" -o "$g/check"
systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 \
    "$g/check" "$model" "$layout" "$g/plugin.json" >"$g/result"
verify
cmp "$g/result" "$e/cache-bindings/report.json"
cat "$g/result"
