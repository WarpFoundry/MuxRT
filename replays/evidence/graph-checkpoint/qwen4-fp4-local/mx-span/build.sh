#!/usr/bin/env bash
# Offline native replay. Use only on the SM120a target.
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected empty output path' >&2;exit 2; }
out=$(realpath -m "$1")
[[ ! -e $out ]] || { echo 'destination exists' >&2;exit 2; }
cd "$(dirname "$0")"
tree=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
mm=extensions/mixed-moe
mx=replays/benchmarks/decoder_panel/mx-tile
git -C "$tree" archive f834a76b "$mm" "$mx" src/platform/native/include \
    src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include |
    tar -x -C "$tmp"
gzip -dc projection.patch.gz | patch -s --batch --fuzz=0 -p1 -d "$tmp/$mm"
cp mx_span.cuh "$tmp/$mm/"
nv="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
flags=(-std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a
    -I"$tmp/src/platform/native/include" -I"$tmp/src/plugins/devices/cuda/native/include"
    -I"$tmp/src/plugins/llm/execution/native/include" -I"$tmp/$mx")
"$nv" "${flags[@]}" -I"$tmp/$mm" check-grid.cu -o "$tmp/check"
"$tmp/check"
"$nv" "${flags[@]}" "$tmp/$mm/stream.cu" -o "$tmp/stream"
"$nv" "${flags[@]}" "$tmp/$mm/worker.cu" -o "$tmp/worker"
strip --strip-debug "$tmp/worker"
jq --slurpfile plan ../dynamic-preload/preload.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tmp/$mm/plugin.json" >"$tmp/plugin.json"
mkdir -p "$out/plugins/mixed-moe"
cp "$tmp/stream" "$out/"
cp "$tmp/worker" "$tmp/plugin.json" "$out/plugins/mixed-moe/"
