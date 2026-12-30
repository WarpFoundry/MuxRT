#!/usr/bin/env bash
# Compare the same plan against two source trees, including non-winning scores.
set -euo pipefail
[[ $# == 6 ]] || { echo 'expected CONTROL_TREE CHECKPOINT LAYOUT PLUGIN.json GPU_UUID REQUESTS.jsonl' >&2;exit 2; }
control=$(realpath -e "$1")
root=$(realpath -e "$2")
layout=$(realpath -e "$3")
plugin=$(realpath -e "$4")
gpu=$5
requests=$(realpath -e "$6")
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
count=$(jq -es 'if length>0 and all(.[];
    (.max_new_tokens|type=="number" and floor==. and .>=1 and .<=2048))
    then map(.max_new_tokens)|add else error("invalid replay lengths") end' "$requests")
cp extensions/mixed-moe/stream.cu "$tmp/stream.cu"
for arm in control candidate;do
    src=$PWD
    if [[ $arm == control ]];then src=$control;fi
    "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
        -arch="${MUXRT_CUDA_ARCH:-sm_120a}" -I"$src/extensions/mixed-moe" \
        -I"$src/src/platform/native/include" -I"$src/src/plugins/devices/cuda/native/include" \
        "$tmp/stream.cu" -o "$tmp/$arm"
    "$tmp/$arm" "$root" "$layout" --execution "$plugin" "$gpu" --raw-logits \
        <"$requests" >"$tmp/$arm.f32"
    [[ $(stat -c %s "$tmp/$arm.f32") == $((count*248320*4)) ]]
done
cmp "$tmp/control.f32" "$tmp/candidate.f32"
jq -n --argjson rows "$count" --arg digest "$(sha256sum <"$tmp/control.f32"|cut -d' ' -f1)" \
   --arg input "$(sha256sum <"$requests"|cut -d' ' -f1)" \
   '{rows:$rows,width:248320,compared:($rows*248320),input_sha256:$input,fp32_sha256:$digest}'
