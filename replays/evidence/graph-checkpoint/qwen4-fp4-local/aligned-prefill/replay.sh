#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT QUESTIONS' >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
root=$(git rev-parse --show-toplevel)
mm=extensions/mixed-moe
mx=replays/benchmarks/decoder_panel/mx-tile
bash requests.sh "$panel" >"$tmp/all"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
bash ../verify-input.sh "$model" | cmp - verified.txt
for name in stream control; do
    tree=$tmp/$name-src
    mkdir "$tree"
    git -C "$root" archive 89dc317b "$mm" "$mx" src/platform/native/include \
        src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include | tar -x -C "$tree"
    flags=()
    if [[ $name == stream ]]; then
        gzip -dc engine.patch.gz | patch -d "$tree/$mm" --batch --fuzz=0 -p1
        cp ../first-mix/norm.cuh ../mixer-stages/partition.cuh ../mx-span/mx_span.cuh "$tree/$mm/"
        flags=(-DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx")
    fi
    "$CUDA_HOME/bin/nvcc" "${flags[@]}" -std=c++17 -O3 --default-stream per-thread \
        -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
        -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
        "$tree/$mm/stream.cu" -o "$tmp/$name"
    jq --slurpfile plan ../input-cache/inputs.json '
        .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
    ' "$tree/$mm/plugin.json" >"$tmp/plugin.json"
    (cd "$tmp";sha256sum plugin.json) | cmp - <(grep '  plugin.json$' binaries.sha256)
    "$tmp/$name" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" \
        <"$tmp/all" >"$tmp/results"
    jq -es -f measure.jq "$tmp/results"
    jq -sc 'map(.token_ids)' "$tmp/results" | cmp - <(gzip -dc "$name.jsonl.gz" |jq -sc 'map(.token_ids)')
done
bash ../verify-input.sh "$model" | cmp - verified.txt
