#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json CORE' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
core=$(realpath -e "$4")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader |sed -n 1p)
mm=extensions/mixed-moe
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){ bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt; }
d=$PWD
verify_core(){
    (cd "$core";head -3 "$d/../first-mix/core.sha256" |sha256sum --strict --check
     sha256sum --strict --check "$d/../mixer-stages/layer.sha256" "$d/../fused-order/segment.sha256")
}
verify_core
verify
sha256sum --strict --check source.sha256
# Use the same offline setup, pack validation and launch as the order replay.
sed -n '1,101p;109,114p;116,134p' ../fused-order/replay.cpp |cat - compare.inc >"$tmp/compare.cpp"
(
cd ../joint-tiles
. "$d/sources.sh"
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$tmp/input"
gzip -dc ../input-cache/inputs1.jsonl.gz |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$tmp/speed"
(cd "$tmp";sha256sum input plugin.json speed)|cmp - inputs.sha256
compile(){
    "$CUDA_HOME/bin/nvcc" -DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx" -std=c++17 -O3 --default-stream per-thread \
        -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
        -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
        "$tree/$mm/stream.cu" -o "$tmp/$1"
}
cp "$tree/$mm/experts.cuh" "$tmp/product.cuh"
gzip -dc "$d/capture.patch.gz" |patch -p1 --batch --fuzz=0 -d "$tree/$mm"
compile initial
patch --batch --fuzz=0 -p1 -d "$tree/$mm" <"$d/round.patch"
compile rounded
cp "$tmp/product.cuh" "$tree/$mm/experts.cuh"
patch --batch --fuzz=0 -p1 -d "$tree/$mm" <"$d/round.patch"
compile candidate
)
g++ -std=c++17 -O2 -I.. -I"$tmp/src/src/platform/native/include" -I"$CUDA_HOME/include" \
    "$tmp/compare.cpp" -lcuda -l:libzstd.so.1 -o "$tmp/compare"
args=("$model" "$layout" --execution "$tmp/plugin.json" "$gpu")
for name in initial rounded;do
    dst="$tmp/$name-out"
    mkdir "$dst"
    jq -c '.rows[]|select(.id==212)|.tokens as $ids|128,256|{input_ids:$ids[:.],max_new_tokens:1,step:512}' "$panel" >"$dst/input"
    scope env MUXRT_LAYER_FILE="$dst/layer" MUXRT_ROUTE_FILE="$dst/ids" "$tmp/$name" "${args[@]}" \
        <"$dst/input" >"$dst/answers"
    (cd "$dst";sha256sum --strict --check "$d/$name.sha256")
    { head -c 1024 "$dst/ids";dd if="$dst/ids" bs=1024 skip=39 count=2 status=none; }|sha256sum |cmp - first-routes.sha256
    timeout 45 "$tmp/compare" "$core" "$dst/layer" "$dst/ids"|cmp - "$name.txt"
done
scope "$tmp/candidate" "${args[@]}" <"$tmp/input" >"$tmp/dev"
jq -es -f ../joint-prefill/picks.jq "$tmp/dev"|cmp - <(gzip -dc candidate.jsonl.gz|jq -es -f ../joint-prefill/picks.jq)
verify_core
verify
for name in speed1 speed2;do
    scope "$tmp/candidate" "${args[@]}" <"$tmp/speed" >"$tmp/$name.jsonl"
    jq -c 'del(.ms,.elapsed_ms)' "$tmp/$name.jsonl" |cmp - <(gzip -dc "$name.jsonl.gz" |jq -c 'del(.ms,.elapsed_ms)')
done
cat "$tmp/"speed{1,2}.jsonl |jq -es --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) \
    -f ../matrix-prefill/speed.jq
verify
