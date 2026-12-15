#!/bin/sh
# Usage: check.sh UNPACKED_RELEASE CHECKPOINT PROFILE
# PROFILE is the directory name under plugins. Set MUXRT_CACHE to reuse data.
set -eu
root=$(realpath "$1")
model=$(realpath "$2")
profile=$root/plugins/$3
bin=$root/bin/muxrt
src=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset MUXRT_MODEL_PLUGINS
g++ -std=c++17 -O3 -fopenmp "$src/reference.cpp" -o "$work/reference"
"$bin" import "$model" "$work/imported"
name=$(jq -r .model "$work/imported/package/muxrt_model.json")
job='{"input_ids":[9707,11,1879,358,646,1520],"max_new_tokens":8}'
OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} "$work/reference" "$model" "$profile/plugin.json" "$job" >"$work/cpu"
jq -nc --arg model "$name" --argjson input "$job" '{id:"test",task:"generate",$model,$input}' |
  "$bin" run "$work/imported/deploy.json" >"$work/result"
jq -e --slurpfile cpu "$work/cpu" '.ok.token_ids == $cpu[0]' "$work/result"
jq -c '.ok.token_ids' "$work/result"
