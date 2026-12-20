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
g++ -std=c++17 -O3 -fopenmp -I"$src/../../../src/platform/native/include" -I"$src/../../../src/plugins/devices/cuda/native/include" "$src/reference.cpp" -o "$work/reference"
"$bin" import "$model" "$work/imported"
name=$(jq -r .model "$work/imported/package/muxrt_model.json")
# Exercise both sides of the scalar/Tensor Core boundary in one service.
for copies in 1 3; do
    job=$(jq -nc --argjson n "$copies" '{input_ids:[range($n) | (9707,11,1879,358,646,1520)], max_new_tokens:8}')
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} "$work/reference" "$model" "$profile/plugin.json" "$job" >"$work/cpu-$copies"
    jq -nc --arg model "$name" --arg id "$copies" --argjson input "$job" '{id:$id,task:"generate",$model,$input}' >>"$work/jobs"
done
"$bin" run "$work/imported/deploy.json" <"$work/jobs" >"$work/result"
jq -es --slurpfile short "$work/cpu-1" --slurpfile long "$work/cpu-3" '
    length == 2 and (map([.id, .ok.token_ids]) | sort) == [["1",$short[0]],["3",$long[0]]]
' "$work/result"
jq -c '[.id,.ok.token_ids]' "$work/result"
