#!/usr/bin/env bash
# Offline native diagnostic on SM120a.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json' >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
tree=$g/tree
mm=extensions/mixed-moe
mx=replays/benchmarks/decoder_panel/mx-tile
mkdir "$tree"
git -C "$root" archive 63137627 "$mm" "$mx" src/platform/native/include \
    src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include |tar -x -C "$tree"
jq --slurpfile plan ../input-cache/inputs.json '
  .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
  "$tree/$mm/plugin.json" >"$g/plugin.json"
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$g/input"
(cd "$g";sha256sum input plugin.json)|cmp - <(head -2 ../joint-prefill/binaries.sha256)
gzip -dc ../input-cache/inputs1.jsonl.gz |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$g/speed"
compile(){
    name=$1
    shift
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$@" "$tree/$mm/stream.cu" -o "$g/$name"
}
compile control
gzip -dc trial.patch.gz|patch --batch --fuzz=0 -s -p1 -d "$tree/$mm"
cp ../mx-span/mx_span.cuh ../first-mix/norm.cuh ../mixer-stages/partition.cuh "$tree/$mm/"
compile fixed -DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx"
(cd "$g";sha256sum speed)|cmp - speed.sha256
verify(){ bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt; }
run(){
    "$g/$1" "$model" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/$2" >"$g/$1-$2"
    jq -sc 'map([.token_ids,.logits,.host_restores])' "$g/$1-$2" |cmp - \
        <(gzip -dc "$1-$2.jsonl.gz"|jq -sc 'map([.token_ids,.logits,.host_restores])')
}
verify
run control speed
run fixed speed
run fixed input
verify
cat "$g/control-speed" "$g/fixed-speed" |jq -es --slurpfile prompts \
    <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f speed.jq
c++ -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI_ROOT/include" \
    "$root/replays/benchmarks/native_stock/kernel_trace.cpp" "$CUPTI_ROOT/lib/libcupti.so.13" \
    -Wl,-rpath,"$CUPTI_ROOT/lib" -o "$g/k.so"
sed -i '/auto begin=Clock::now();/a\        result["begin"]=std::chrono::duration_cast<std::chrono::nanoseconds>(begin.time_since_epoch()).count();' "$tree/$mm/stream.cu"
compile traced -DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx"
mkdir "$g/traces"
CUDA_INJECTION64_PATH="$g/k.so" MUXRT_TRACE_MEMORY=1 MUXRT_TRACE_DIR="$g/traces" \
    "$g/traced" "$model" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/speed" >"$g/results"
jq -c 'del(.begin,.elapsed_ms,.ms)' "$g/results"|cmp - \
    <(gzip -dc fixed-speed.jsonl.gz|jq -c 'del(.elapsed_ms,.ms)')
jq -sr --slurpfile req "$g/speed" 'to_entries[]|[.value.begin,($req[.key].input_ids|length),
    (.value.token_ids|length),.value.host_restores.prefill]|@tsv' "$g/results" >"$g/times"
sed -e 's/|mx_activation/|mx_activation|mx_span|mx_tile/' -e 's/EncodingE0/EncodingE0|partitioned/' \
    -e 's/grouped_wave/tensor_wave|grouped_wave/' ../prefill-workspace/activity.awk >"$g/activity.awk"
LC_ALL=C sort -S 96M -T "$g" -k1,1n "$g/traces/"*.tsv |awk -f "$g/activity.awk" "$g/times" - >"$g/activity.txt"
jq -R 'split(" ")|map(tonumber)' "$g/activity.txt" |jq -es -f activity.jq
verify
