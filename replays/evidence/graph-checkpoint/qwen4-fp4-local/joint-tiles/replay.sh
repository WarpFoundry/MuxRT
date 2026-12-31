#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader |sed -n 1p)
mm=extensions/mixed-moe
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){ bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt; }
tree=$tmp/src
mx=replays/benchmarks/decoder_panel/mx-tile
mkdir "$tree"
git -C "$root" archive 24e14c95 "$mm" "$mx" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include |tar -x -C "$tree"
jq --slurpfile plan ../pinned-preload/plan.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$tmp/plugin.json"
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$tmp/input"
gzip -dc ../input-cache/inputs1.jsonl.gz |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$tmp/speed"
(cd "$tmp";sha256sum input plugin.json speed)|cmp - inputs.sha256
compile(){
    "$CUDA_HOME/bin/nvcc" -DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx" -std=c++17 -O3 --default-stream per-thread \
        -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
        -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
        "$tree/$mm/stream.cu" -o "$tmp/$1"
}
apply_diff(){ gzip -dc "$1.patch.gz"|patch --batch --fuzz=0 -p1 -d "$tree/$mm"; }
apply_diff ../matrix-prefill/trial
cp ../mx-span/mx_span.cuh ../first-mix/norm.cuh ../mixer-stages/partition.cuh "$tree/$mm/"
compile prior
apply_diff wide
compile wide
cp grid.cuh "$tree/$mm/"
patch --batch --fuzz=0 -p1 -d "$tree/$mm" <grid.patch
compile grid
apply_diff product
compile product
verify
run(){
    scope "$tmp/$1" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" <"$tmp/$2" >"$tmp/$3" 2>"$tmp/log"
    grep -Fx 'Host pinned 6936330240 total 6936330240' "$tmp/log"
}
for name in prior1 wide1 wide2 prior2 grid1;do
    run "${name%?}" speed "$name.jsonl"
    jq -c 'del(.ms,.elapsed_ms)' "$tmp/$name.jsonl"|cmp - <(gzip -dc "$name.jsonl.gz"|jq -c 'del(.ms,.elapsed_ms)')
done
for name in wide1 wide2 grid1;do
    cat "$tmp/prior${name: -1}.jsonl" "$tmp/$name.jsonl"|jq -es --slurpfile prompts \
        <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq
done
run product input dev
jq -es -f ../joint-prefill/picks.jq "$tmp/dev"|cmp - <(gzip -dc product.jsonl.gz|jq -es -f ../joint-prefill/picks.jq)
run grid input grid-dev
jq -c '[.token_ids,.logits]' "$tmp/grid-dev" |cmp - <(gzip -dc grid.jsonl.gz|jq -c '[.token_ids,.logits]')
verify
