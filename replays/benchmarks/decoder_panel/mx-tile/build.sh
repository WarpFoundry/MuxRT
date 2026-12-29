#!/usr/bin/env bash
# Build the isolated SM120a replay without modifying the installed worker.
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected NEW_PLUGIN_DIRECTORY' >&2;exit 2; }
dest=$(realpath -m "$1")/mixed-moe
[[ ! -e "$dest" ]] || { echo 'choose an unused plugin directory' >&2;exit 2; }
here=$(dirname "$(realpath -e "$0")")
cd "$here/../../../.."
src=extensions/mixed-moe
plan=replays/evidence/graph-checkpoint/qwen4-fp4-local/placement-trials/broad-plan.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
mkdir "$work/trial"
cp "$src"/*.{hpp,cuh} "$src/worker.cu" "$work/trial/"
gzip -dc "$here/projection.patch.gz" | patch -d "$work/trial" -p1 --fuzz=0 --batch --forward
nvcc="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
flags=(-std=c++17 -gencode arch=compute_120a,code=sm_120a --default-stream per-thread -O3)
"$nvcc" "${flags[@]}" "$here/check.cu" -o "$work/check"
"$work/check"
"$nvcc" "${flags[@]}" -I"$here" -Isrc/platform/native/include \
    -Isrc/plugins/llm/execution/native/include -Isrc/plugins/devices/cuda/native/include \
    "$work/trial/worker.cu" -o "$work/worker"
strip --strip-debug "$work/worker"
jq --slurpfile plan "$plan" '.source_sha256=$plan[0].source_sha256 |
    .execution=($plan[0]|del(.source_sha256))' "$src/plugin.json" >"$work/plugin.json"
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
cp "$work/worker" "$work/plugin.json" "$dest/"
sha256sum "$dest/worker"
