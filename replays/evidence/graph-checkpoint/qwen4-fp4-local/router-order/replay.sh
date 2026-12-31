#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json CORE' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
core=$(realpath -e "$4")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
tree=$g/tree
mm=extensions/mixed-moe
mkdir "$tree"
git -C "$root" archive 9d063156 "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include|tar -x -C "$tree"
sed -i '/if (single) std::sort(order,order+k_);/r coeff.inc' "$tree/$mm/experts.cuh"
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$g/plugin.json"
for spec in ../reference-lengths ../transfer-sets;do
    jq -c --arg mode edge -f "$spec/inputs.jq" "$panel" |
        jq -sc '.[:8][]|{input_ids:.[3],max_new_tokens:1,step:512}'
done >"$g/native-in"
(cd "$g"; sha256sum native-in plugin.json)|cmp - ../transfer-sets/inputs.sha256
sed -i '/rank_rows<<<rows/r capture.inc' "$tree/$mm/experts.cuh"
build(){
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$@" "$tree/$mm/stream.cu" -o "$g/stream"
}
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
verify(){ bash ../verify-input.sh "$model"|cmp - ../first-mix/verified.txt; }
run(){ "$g/stream" "$model" "$layout" --execution "$g/plugin.json" "$gpu"; }
verify
here=$PWD
(cd "$core";head -3 "$here/../first-mix/core.sha256"|sha256sum --strict --check
 sha256sum --strict --check "$here/../mixer-stages/layer.sha256")
build
export MUXRT_LOGIT_FILE="$g/logits" MUXRT_COEFF_FILE="$g/coeff"
run <"$g/native-in" >"$g/out"
(cd "$g";sha256sum logits coeff)|cmp - capture.sha256
g++ -std=c++17 -O2 -I.. -I"$tree/src/platform/native/include" -I"$CUDA_HOME/include" \
    test.cpp -lcuda -l:libzstd.so.1 -o "$g/test"
"$g/test" "$core" "$g/logits" "$g/coeff"|cmp - results.txt
git -C "$root" show 9d063156:"$mm/experts.cuh" >"$tree/$mm/experts.cuh"
jq -ce "[.rows[].id]" "$panel" |cmp - <(jq -c "[.rows[][0]]" ../routed-batches/questions-tokens.json)
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$g/input"
(cd "$g";sha256sum input plugin.json)|cmp - <(head -2 ../joint-prefill/binaries.sha256)
compare(){
    run <"$g/input" >"$g/result"
    jq -es -f ../joint-prefill/picks.jq "$g/result"|cmp - <(gzip -dc "$1.jsonl.gz"|jq -es -f ../joint-prefill/picks.jq)
}
for trial in tie full;do
    patch --batch --fuzz=0 -s -p1 -d "$tree/$mm" <"$trial.patch"
    build
    compare "$trial"
done
tree=$g/matrix
mx=replays/benchmarks/decoder_panel/mx-tile
mkdir "$tree"
git -C "$root" archive 63137627 "$mm" "$mx" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include |tar -x -C "$tree"
for trial in tie full;do
    patch --batch --fuzz=0 -s -p1 -d "$tree/$mm" <"$trial.patch"
done
gzip -dc ../matrix-prefill/trial.patch.gz|patch --batch --fuzz=0 -s -p1 -d "$tree/$mm"
cp ../mx-span/mx_span.cuh ../first-mix/norm.cuh ../mixer-stages/partition.cuh "$tree/$mm/"
build -DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx"
compare matrix
verify
