#!/usr/bin/env bash
# Offline diagnostic for the verified GB206 build only.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected CORE MODEL LAYOUT DEVELOPMENT.json' >&2; exit 2; }
core=$(realpath -e "$1")
model=$(realpath -e "$2")
layout=$(realpath -e "$3")
panel=$(realpath -e "$4")
cd "$(dirname "$0")"
d=$PWD
root=$(git rev-parse --show-toplevel)
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
(cd "$core";head -3 "$d/../first-mix/core.sha256"|sha256sum --strict --check)
bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt
mm=extensions/mixed-moe
tree=$g/tree
mkdir "$tree"
git -C "$root" archive 7fda2af8fd8e25c52554eced54d1b00faf1bff2d "$mm" src/platform/native/include \
    src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include | tar -x -C "$tree"
jq -c '.rows[]|select(.id==212)|.tokens as $ids|128,256|{input_ids:$ids[:.],max_new_tokens:1,step:512}' "$panel" >"$g/input"
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
' "$tree/$mm/plugin.json" >"$g/plugin.json"
compile(){
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$g/$1"
}
sed -i '/unsigned id=0xffff-(keys\[rank\]/a\                if (rows==128 || rows==256) std::fputc(id,route_file);' "$tree/$mm/experts.cuh"
sed -i '/^        shared_rows(x,out,rows,scratch);/a\        static auto route_file=std::fopen(std::getenv("MUXRT_ROUTE_FILE"),"wb");\n        if (!route_file) throw std::runtime_error("route output");' "$tree/$mm/experts.cuh"
compile native
args=("$model" "$layout" --execution "$g/plugin.json" "$gpu")
MUXRT_ROUTE_FILE="$g/ids" "$g/native" "${args[@]}" --raw-logits <"$g/input" >"$g/pair"
(cd "$g";sha256sum --check --strict "$d/inputs.sha256")
g++ -std=c++17 -O2 -I.. -I"$tree/src/platform/native/include" -I"$CUDA_HOME/include" \
    packing.cpp -lcuda -l:libzstd.so.1 -o "$g/packing"
"$g/packing" "$core" "$g/ids" "$g/maps" >"$g/placements.txt"
bash summarize.sh "$g/placements.txt"
sed -i '/if (single) std::sort(order,order+k_);/r reorder.inc' "$tree/$mm/experts.cuh"
compile permuted
for i in {0..16};do cat "$g/input";done >"$g/repeated"
MUXRT_ROUTE_FILE="$g/observed" MUXRT_ORDER_FILE="$g/maps" \
    "$g/permuted" "${args[@]}" --raw-logits <"$g/repeated" >"$g/out"
test "$(wc -c <"$g/pair")" = 1986560
(cd "$g";sha256sum --check --strict "$d/pair.sha256")
for i in {0..16};do cat "$g/ids";done |cmp - "$g/observed"
for i in {0..16};do cat "$g/pair";done |cmp - "$g/out"
bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt
