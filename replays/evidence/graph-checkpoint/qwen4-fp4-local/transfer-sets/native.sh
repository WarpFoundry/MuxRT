#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
tree=$g/tree
mm=extensions/mixed-moe
mkdir "$tree"
git -C "$root" archive 0756500c "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include|tar -x -C "$tree"
sed -i '/if (single) std::sort(order,order+k_);/r capture.inc' "$tree/$mm/experts.cuh"
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$g/plugin.json"
for spec in ../reference-lengths .;do
    jq -c --arg mode edge -f "$spec/inputs.jq" "$panel" |
        jq -sc '.[:8][]|{input_ids:.[3],max_new_tokens:1,step:512}'
done >"$g/native-in"
(cd "$g"; sha256sum native-in plugin.json)|cmp - inputs.sha256
cat "$g/native-in" >"$g/chunks"
jq -c 'select((.input_ids|length)==256)|.step=128' "$g/native-in" >>"$g/chunks"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
    -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
    -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$g/native"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
verify(){ bash ../verify-input.sh "$model"|cmp - ../first-mix/verified.txt; }
verify
MUXRT_ROUTE_FILE="$g/route" "$g/native" "$model" "$layout" --execution "$g/plugin.json" "$gpu" \
    --raw-logits <"$g/chunks" >"$g/scores"
verify
test "$(wc -l <"$g/route")" = 798
awk 'NR<=640{printf "%s%s",$2,(NR%40?" ":"\n")}' "$g/route"|cmp - native.txt
test "$(wc -c <"$g/scores")" = 17879040
sha256sum <"$g/scores"|cmp - scores.sha256
dd if="$g/scores" bs=993280 skip=10 count=2 status=none|cmp - <(tail -c 1986560 "$g/scores")
