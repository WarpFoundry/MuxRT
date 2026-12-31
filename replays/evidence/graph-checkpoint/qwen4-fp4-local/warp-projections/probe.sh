#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$(realpath -e "$0")")
cd "$d/../../../../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
mm=extensions/mixed-moe
rev=1541d312c4300e91d90d5ec4729bd14414e92799
timing(){
    awk '/ at /{print $4}' | jq -sc -f "$d/timing.jq"
}
check(){
    cmp "$1.sha" "$d/../expert-retention/base.sha"
    test "$(cat "$1.bytes")" = 1072742400
}
prepare(){
    local name=$1 tree=$tmp/$1-src
    mkdir "$tree"
    git archive "$rev" "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include | tar -x -C "$tree"
    if [[ $name != base ]]; then
        gzip -dc "$d/$name.patch.gz" | patch -s --batch --fuzz=0 -d "$tree/$mm" -p1
    fi
    sha256sum <"$tree/$mm/projection.cuh" | cmp - "$d/$name.source"
}
if [[ $# == 0 ]]; then
    for name in base warp half; do
        prepare "$name"
        check "$d/$name"
        gzip -dc "$d/$name.log.gz" | timing | jq -c --arg name "$name" '{name:$name,results:.}'
    done
    exit
fi
[[ $# == 3 || $# == 4 ]] || { echo 'expected MODEL LAYOUT QUESTIONS [BINARY]' >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
verify(){
    bash "$d/../verify-input.sh" "$model" | cmp - "$d/../aligned-prefill/verified.txt"
}
verify
bash "$d/../restore-counts/requests.sh" "$panel" >"$tmp/in"
sha256sum <"$tmp/in" | cmp - "$d/../restore-counts/requests.sha256"
git show "$rev:$mm/plugin.json" | jq --slurpfile plan "$d/../input-cache/inputs.json" '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
' >"$tmp/plugin.json"
(cd "$tmp"; sha256sum plugin.json in) | cmp - <(tail -2 "$d/binaries.sha256")
probe(){
    local binary=$1
    sha256sum "$binary"
    # Wait for the counter before checking the stream length.
    mkfifo "$tmp/stream"
    wc -c <"$tmp/stream" >"$tmp/run.bytes" &
    local counter=$!
    "$binary" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" --raw-logits \
        <"$tmp/in" 2>"$tmp/run.log" | tee "$tmp/stream" | sha256sum >"$tmp/run.sha" ||
        { tail "$tmp/run.log" >&2; return 1; }
    wait "$counter"
    rm "$tmp/stream"
    check "$tmp/run"
    timing <"$tmp/run.log"
}
if [[ $# == 4 ]]; then
    probe "$(realpath -e "$4")"
else
    for name in base warp half; do
        prepare "$name"
        tree=$tmp/$name-src
        "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
            -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
            -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
            "$tree/$mm/stream.cu" -o "$tmp/$name"
        probe "$tmp/$name"
    done
fi
verify
