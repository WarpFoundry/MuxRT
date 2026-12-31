#!/usr/bin/env bash
# Offline diagnostic for the verified GB206 build only.
set -euo pipefail
guards=()
if [[ ${1:-} == --guard-scales ]];then guards=("$1");shift;fi
[[ $# == 4 ]] || { echo 'expected [--guard-scales] CORE MODEL LAYOUT DEVELOPMENT.json' >&2; exit 2; }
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
verify_core(){ (cd "$core"; head -3 "$d/../first-mix/core.sha256"|sha256sum --strict --check; sha256sum --strict --check "$d/../mixer-stages/layer.sha256" "$d/../fused-order/segment.sha256" "$d/layers.sha256") >&2; }
verify_core
bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt
mm=extensions/mixed-moe
tree=$g/tree
mkdir "$tree"
git -C "$root" archive 01c573feac5bb53779af4bc31f5391159ac6c826 "$mm" src/platform/native/include \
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
sed -i '/if (single) std::sort(order,order+k_);/r ../fused-order/capture.inc' "$tree/$mm/experts.cuh"
sed -i 's/if ((rows==128 || rows==256) \&\& prefix_=="model.language_model.layers.0.mlp.")/if (rows==128 || rows==256)/' "$tree/$mm/experts.cuh"
compile native
systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 env \
    MUXRT_LAYER_FILE="$g/all-layer" MUXRT_ROUTE_FILE="$g/all-ids" \
    "$g/native" "$model" "$layout" --execution "$g/plugin.json" "$gpu" --raw-logits \
    <"$g/input" >"$g/all-pair"
(cd "$g";sha256sum --check --strict "$d/inputs.sha256") >&2
g++ -std=c++17 -O2 -I.. -I"$tree/src/platform/native/include" -I"$CUDA_HOME/include" \
    replay.cpp -lcuda -l:libzstd.so.1 -o "$g/replay"
for rep in 1 2 3; do
    timeout 100 "$g/replay" "$core" "$g/all-layer" "$g/all-ids" "${guards[@]}" >"$g/r$rep"
    if (( ${#guards[@]} ));then cmp "$g/r$rep" guards.txt;fi
done
verify_core
bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt
if (( ${#guards[@]} ));then cat "$g/r1";else cat "$g/"r{1,2,3};fi
