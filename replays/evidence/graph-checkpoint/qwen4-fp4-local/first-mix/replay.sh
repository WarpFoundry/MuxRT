#!/usr/bin/env bash
# This fixture is specific to the locally verified Flare 0.7.8 build.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected CORE MODEL LAYOUT DEVELOPMENT.json' >&2;exit 2; }
core=$(realpath -e "$1")
model=$(realpath -e "$2")
layout=$(realpath -e "$3")
dev=$(realpath -e "$4")
cd "$(dirname "$0")"
here=$PWD
root=$(git rev-parse --show-toplevel)
(cd "$core";sha256sum --check --strict "$here/core.sha256")
bash ../verify-input.sh "$model" |cmp - verified.txt
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
mm=extensions/mixed-moe
git -C "$root" archive fa0eb20d "$mm" src/platform/native/include \
    src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include | tar -x -C "$g"
flags=(-I.. -I"$g/$mm" -I"$g/src/platform/native/include"
    -I"$g/src/plugins/devices/cuda/native/include" -I"$g/src/plugins/llm/execution/native/include"
    -I"${CUDA_HOME:?}/include")
nv=("$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread
    -gencode arch=compute_120a,code=sm_120a "${flags[@]}")
jq -ec '[.samples[]|select((.prompt|length)==128 and (.warmup==false))|.prompt]' \
    ../../hyperflare-baseline/samples.json >"$g/ids"
jq -cn '[range(16) as $r|[range(128) as $i|((($r*128+$i)*65537+248319)%248320)]]' >"$g/probe"
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$dev" >"$g/input"
jq -ce '[.rows[].id]' "$dev"|cmp - <(jq -c '[.rows[][0]]' ../routed-batches/questions-tokens.json)
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$g/$mm/plugin.json" >"$g/plugin.json"
(cd "$g";sha256sum ids probe input plugin.json)|cmp - <(tail -4 replay.sha256)
c++ -std=c++17 -O2 "${flags[@]}" reference.cpp -l:libzstd.so.1 -lcuda -o "$g/ref"
c++ -std=c++17 -O2 compare.cpp -o "$g/compare"
"${nv[@]}" native.cu -o "$g/native"
cp norm.cuh "$g/$mm/"
sed '/^using namespace mixed_moe;/a#include "norm.cuh"' native.cu |
    sed 's/group_norm<<</paired_norm<<</' >"$g/trial.cu"
"${nv[@]}" "$g/trial.cu" -o "$g/trial"
for set in '' 2;do
    prompts=ids count=8
    if [[ $set == 2 ]];then prompts=probe count=16;fi
    "$g/ref" "$core" "$g/$prompts" "$g/f$set"
    "$g/native" "$model" "$layout" "$g/$prompts" "$g/n$set"
    "$g/trial" "$model" "$layout" "$g/$prompts" "$g/t$set"
    for arm in n t;do
        "$g/compare" "$g/f$set" "$g/$arm$set" "$count" 2>"$g/delta"|cmp - "$arm$set.txt"
        if [[ $arm == n ]];then cmp "$g/delta" "n$set.delta";else test ! -s "$g/delta";fi
    done
    cmp "$g/f$set" "$g/t$set"
done
(cd "$g";sha256sum --check --strict "$here/replay.sha256")
sed -i '/^struct Mixer {/i#include "norm.cuh"' "$g/$mm/hybrid.cuh"
sed -i 's/group_norm<<<dim3(4,rows)/paired_norm<<<dim3(4,rows)/' "$g/$mm/hybrid.cuh"
"${nv[@]}" "$g/$mm/stream.cu" -o "$g/stream"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
"$g/stream" "$model" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/input" >"$g/out"
bash ../verify-input.sh "$model" |cmp - verified.txt
jq -es -f ../joint-prefill/picks.jq "$g/out" | cmp - picks.json
