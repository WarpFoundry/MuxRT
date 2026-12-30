#!/usr/bin/env bash
# Recompute native score summaries using separate, disposable source trees.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected CHECKPOINT LAYOUT PLUGIN.json DEVELOPMENT.json' >&2;exit 2; }
root=$(realpath -e "$1") layout=$(realpath -e "$2")
plugin=$(realpath -e "$3") panel=$(realpath -e "$4")
here=$(realpath -e "$(dirname "$0")")
cd "$here"
[[ $(sha256sum <"$panel"|cut -d' ' -f1) == 1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ]]
[[ $(sha256sum <"$plugin"|cut -d' ' -f1) == "$(awk '$2=="pair/package/plugin.json"{print $1}' ../preloaded-pairs/binaries.sha256)" ]]
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cuda=${CUDA_HOME:-/usr/local/cuda}
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')
c++ -std=c++17 -O3 -I"$cuda/include" audit.cpp -o "$tmp/audit"
tree=$(git rev-parse --show-toplevel)
mm=extensions/mixed-moe
bash ../verify-input.sh "$root" | cmp - verified.txt
for mode in a8 a16 terminal;do
    mkdir "$tmp/$mode"
    git -C "$tree" archive 778c72e9 "$mm" | tar -x -C "$tmp/$mode"
    if [[ $mode != a8 ]];then
        gzip -dc "$mode.patch.gz" | (cd "$tmp/$mode";git apply -)
    fi
    "$cuda/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -arch=sm_120 \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        "$tmp/$mode/$mm/stream.cu" -o "$tmp/stream"
    jq -c '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" |
        "$tmp/stream" "$root" "$layout" --execution "$plugin" "$gpu" --raw-logits \
        >"$tmp/$mode.f32"
    (cd "$tmp"; grep "  $mode.f32$" "$here/rows.sha256" | sha256sum -c -)
    "$tmp/audit" ../routed-batches/questions-tokens.json "$mode" <"$tmp/$mode.f32" |
        cmp - <(gzip -dc "$mode.json.gz")
    rm "$tmp/$mode.f32"
done
bash ../verify-input.sh "$root" | cmp - verified.txt
