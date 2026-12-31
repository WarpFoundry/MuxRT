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
tree=$tmp/tree
mkdir "$tree"
git -C "$root" archive 525f33a2 "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include |tar -x -C "$tree"
jq --slurpfile plan ../pinned-preload/plan.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$tmp/plugin.json"
gzip -dc ../input-cache/inputs1.jsonl.gz |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$tmp/speed"
bash ../restore-counts/requests.sh "$panel" >"$tmp/in"
(cd "$tmp";sha256sum speed in plugin.json)|cmp - inputs.sha256
compile(){
    "$CUDA_HOME/bin/nvcc" -Xptxas=-v -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$tmp/$1"
}
g=$tmp
c++ -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI_ROOT/include" \
    "$root/replays/benchmarks/native_stock/kernel_trace.cpp" "$CUPTI_ROOT/lib/libcupti.so.13" \
    -Wl,-rpath,"$CUPTI_ROOT/lib" -o "$g/k.so"
sed -i '/auto begin=Clock::now();/a\        result["begin"]=std::chrono::duration_cast<std::chrono::nanoseconds>(begin.time_since_epoch()).count();' "$tree/$mm/stream.cu"
compile traced
verify
mkdir "$g/traces"
scope env CUDA_INJECTION64_PATH="$g/k.so" MUXRT_TRACE_MEMORY=1 MUXRT_TRACE_DIR="$g/traces" \
    "$g/traced" "$model" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/speed" >"$g/results"
jq -c '[.token_ids,.logits]' "$g/results"|sha256sum |cmp - trace.sha256
jq -sr --slurpfile req "$g/speed" 'to_entries[]|[.value.begin,($req[.key].input_ids|length),
    (.value.token_ids|length),.value.host_restores.prefill]|@tsv' "$g/results" >"$g/times"
LC_ALL=C sort -S 96M -T "$g" -k1,1n "$g/traces/"*.tsv |awk -f ../prefill-workspace/activity.awk "$g/times" - >"$g/activity.txt"
jq -R 'split(" ")|map(tonumber)' "$g/activity.txt"|jq -es -f ../matrix-prefill/activity.jq
jq -R 'split(" ")|map(tonumber)' "$g/activity.txt"|jq -es --slurpfile reference ../gb206-replay/device/prefill.json -f budget.jq
git -C "$root" show 525f33a2:"$mm/stream.cu" >"$tree/$mm/stream.cu"
for name in lean warp base;do
    git -C "$root" show 525f33a2:"$mm/projection.cuh" >"$tree/$mm/projection.cuh"
    if [[ $name != base ]];then gzip -dc "$name.patch.gz"|patch --batch --fuzz=0 -p1 -d "$tree/$mm";fi
    compile "$name"
    scope "$g/$name" "$model" "$layout" --execution "$g/plugin.json" "$gpu" --raw-logits \
        <"$g/in" 2>"$g/log" |sha256sum |cmp - ../expert-retention/base.sha
    grep -Fx 'Host pinned 6936330240 total 6936330240' "$g/log"
    awk '/ at /{print $4}' "$g/log"|jq -sc -f ../warp-projections/timing.jq
done
verify
