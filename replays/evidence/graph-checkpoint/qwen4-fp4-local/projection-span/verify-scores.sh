#!/usr/bin/env bash
# Compare every development logit without retaining vocabulary dumps.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected MODEL LAYOUT PLUGIN.json QUESTIONS.json' >&2;exit 2; }
here=$(realpath "$(dirname "$0")")
tree=$(git -C "$here" rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')
verify(){
    bash "$here/../verify-input.sh" "$1" | cmp - "$here/../vocabulary-rounding/verified.txt"
}
verify "$1"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -arch=sm_120 \
    -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
    "$tree/extensions/mixed-moe/stream.cu" -o "$tmp/stream"
jq -ec 'if (.rows|length)==384 then .rows[]|{input_ids:.tokens,max_new_tokens:1,step:512} else error("panel") end' "$4" |
    "$tmp/stream" "$1" "$2" --execution "$3" "$gpu" --raw-logits |
    sha256sum >"$tmp/scores"
cmp "$here/full.sha256" "$tmp/scores"
verify "$1"
