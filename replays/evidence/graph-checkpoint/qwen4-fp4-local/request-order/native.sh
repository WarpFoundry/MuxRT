#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected MODEL LAYOUT QUESTIONS GPU_UUID' >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
questions=$(realpath -e "$3")
gpu=$4
d=$(dirname "$(realpath -e "$0")")
cd "$d/../../../../.."
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
mm=extensions/mixed-moe
plan=$d/../input-cache/inputs.json
bash "$d/../verify-input.sh" "$model" | cmp - "$d/verified.txt"
jq -c -f "$d/order.jq" "$questions" >"$g/schedule"
jq -c '{input_ids:.tokens,max_new_tokens:1,step:512}' "$g/schedule" >"$g/input"
tree=$g/engine
mkdir -p "$tree"
git archive bc0d7078 "$mm" src/platform/native/include src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include|tar -x -C "$tree"
jq --slurpfile plan "$plan" '.source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' "$tree/$mm/plugin.json" >"$g/plugin.json"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$g/stream" >"$g/build.log" 2>&1 || { head -c340 "$g/build.log"
exit 1
 }

(cd "$g"; sha256sum schedule input plugin.json) | cmp - <(head -3 "$d/binaries.sha256")
c++ -O2 -std=c++17 -Wall -Wextra replays/benchmarks/decoder_panel/check-repeat.cpp -o "$g/compare"
"$g/stream" "$model" "$layout" --execution "$g/plugin.json" "$gpu" --raw-logits <"$g/input" |
    "$g/compare" "$g/input" 248320 | cmp - <(gzip -dc "$d/native.jsonl.gz")
bash "$d/../verify-input.sh" "$model" | cmp - "$d/verified.txt"
