#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected CORE MODEL LAYOUT DEVELOPMENT.json' >&2; exit 2; }
CORE=$(realpath -e "$1")
q=$(realpath -e "$2")
layout=$(realpath -e "$3")
panel=$(realpath -e "$4")
cd "$(dirname "$0")/../../../../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
z=$e/merge-policy
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){
    bash "$e/verify-input.sh" "$q" |cmp - "$e/first-mix/verified.txt"
    [[ $(sha256sum <"$layout"|cut -d' ' -f1) == fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb ]]
    (cd "$CORE"
     head -3 "$OLDPWD/$e/first-mix/core.sha256"|sha256sum --strict -c -
     sha256sum --strict -c "$OLDPWD/$z/globals.sha256")
}
verify
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$g/input"
gzip -dc "$e/input-cache/inputs1.jsonl.gz" |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$g/speed"
jq --slurpfile plan "$e/pinned-preload/plan.json" '.source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256)) | .compute_mode="uniform-matrix"' "$mm/plugin.json" >"$g/plugin.json"
(cd "$g";sha256sum plugin.json input speed) |cmp - <(sed -n '2,4p' "$e/mapped-promotion/native.sha256")
cat "$g/speed" "$g/input" >"$g/cases"
compile(){
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX \
        -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
        -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
        "$1/stream.cu" -o "$g/$2"
    strip --strip-debug "$g/$2"
}
run(){
    scope "$g/$1" "$q" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/cases" >"$g/$1.jsonl" 2>"$g/$1.log"
    jq -es 'length==429 and all(.[]; .error==null)' "$g/$1.jsonl"
}
cp -r "$mm" "$g/fused"
gzip -dc "$z/both.patch.gz" |patch --fuzz=0 -s -d "$g/fused" -p1
cp -r "$g/fused" "$g/mlp"
gzip -dc "$z/restore-attention.patch.gz" |patch --fuzz=0 -s -d "$g/mlp" -p1
g++ -std=c++17 -O2 -I"$e" -Isrc/platform/native/include -I"$CUDA_HOME/include" "$z/probe.cpp" -lcuda -l:libzstd.so.1 -o "$g/probe"
"$g/probe" "$CORE" "$g/fixture" |cmp - "$z/formulas.txt"
for dir in "$mm" "$g/fused";do
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX \
        -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
        -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
        -I"$dir" "$z/native.cu" -o "$g/test"
    "$g/test" "$g/fixture"
done |cmp - "$z/native.txt"
compile "$g/fused" pair
run pair
compile "$g/mlp" shared
run shared
verify
for name in pair shared;do
    jq -c '[.token_ids,.logits]' "$g/$name.jsonl" >"$g/output"
    gzip -dc "$z/$name.jsonl.gz" |jq -c '[.token_ids,.logits]' |cmp - "$g/output"
done
bash "$z/check.sh"
