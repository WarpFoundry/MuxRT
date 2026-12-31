#!/usr/bin/env bash
# Run from the revision that introduced this replay.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT GPU_UUID' >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
d=$(dirname "$(realpath -e "$0")")
cd "$d/../../../../.."
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
bash "$d/../verify-input.sh" "$model" | cmp - "$d/verified.txt"
bash "$d/requests.sh" >"$g/in"
sha256sum <"$g/in" | cmp - "$d/requests.sha256"
mm=extensions/mixed-moe
jq --slurpfile plan "$d/../input-cache/inputs.json" '
  .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
' "$mm/plugin.json" >"$g/plugin.json"
for name in control trial; do
    tree=$g/$name
    mkdir "$tree"
    rev=HEAD
    if [[ $name == control ]]; then rev=70cb90c6; fi
    git archive "$rev" "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include | tar -x -C "$tree"
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
        -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
        -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
        "$tree/$mm/stream.cu" -o "$tree/stream"
done
for name in control trial trial control; do
    echo "$name" >&2
    "$g/$name/stream" "$model" "$layout" --execution "$g/plugin.json" "$3" --raw-logits <"$g/in" |
        sha256sum | cmp - "$d/control.sha"
done
bash "$d/../verify-input.sh" "$model" | cmp - "$d/verified.txt"
