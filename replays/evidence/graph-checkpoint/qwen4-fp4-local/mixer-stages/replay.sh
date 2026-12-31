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
(cd "$core";sha256sum --check --strict "$here/../first-mix/core.sha256" "$here/layer.sha256")
bash ../verify-input.sh "$model" |cmp - verified.txt
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
mm=extensions/mixed-moe
git -C "$root" archive c76df23d "$mm" src/platform/native/include \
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
(cd "$g";sha256sum ids probe input plugin.json)|cmp - <(tail -4 ../first-mix/replay.sha256)
c++ -std=c++17 -O2 "${flags[@]}" ../first-mix/reference.cpp -l:libzstd.so.1 -lcuda -o "$g/prefix"
c++ -std=c++17 -O2 "${flags[@]}" reference.cpp -l:libzstd.so.1 -lcuda -o "$g/ref"
c++ -std=c++17 -O2 compare.cpp -o "$g/compare"
cp ../first-mix/norm.cuh partition.cuh "$g/$mm/"
sed '/^using namespace mixed_moe;/a#include "norm.cuh"' ../first-mix/native.cu |
    sed 's/group_norm<<</paired_norm<<</' >"$g/norm.cu"
"${nv[@]}" "$g/norm.cu" -o "$g/norm"
"${nv[@]}" native.cu -o "$g/base"
"${nv[@]}" -DTRIAL native.cu -o "$g/trial"
for a in ids probe;do
    "$g/prefix" "$core" "$g/$a" "$g/$a.ref"
    "$g/norm" "$model" "$layout" "$g/$a" "$g/$a.native"
    cmp "$g/$a.ref" "$g/$a.native"
    for n in 128 256 512;do
        "$g/ref" "$core" "$g/$a.ref" "$g/$a.$n" "$n"
        for arm in base trial;do
            "$g/$arm" "$model" "$layout" "$g/$a.native" "$g/$a.$n" "$n" |
                awk -v a="$a" -v n="$n" -v arm="$arm" '{print a,n,arm,$0}' >>"$g/results"
        done
    done
    "$g/compare" "$g/$a.128" "$g/$a.256" >>"$g/shapes"
    cmp "$g/$a.256" "$g/$a.512"
done
(cd "$g";sha256sum --strict --check "$here/stages.sha256")
cmp "$g/results" results.txt
cmp "$g/shapes" shapes.txt
gzip -dc engine.patch.gz|patch -p1 -s --batch --fuzz=0 -d "$g/$mm"
"${nv[@]}" "$g/$mm/stream.cu" -o "$g/stream"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
"$g/stream" "$model" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/input" >"$g/out"
bash ../verify-input.sh "$model" |cmp - verified.txt
jq -es -f ../joint-prefill/picks.jq "$g/out" | cmp - picks.json
