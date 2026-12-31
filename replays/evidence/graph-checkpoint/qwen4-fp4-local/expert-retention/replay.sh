#!/usr/bin/env bash
# Check out the revision adding this evidence before running.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT QUESTIONS' >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
d=$(dirname "$(realpath -e "$0")")
cd "$d/../../../../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
bash "$d/../verify-input.sh" "$model" |cmp - "$d/verified.txt"
bash "$d/../restore-counts/requests.sh" "$panel" >"$tmp/in"
sha256sum <"$tmp/in" | cmp - "$d/../restore-counts/requests.sha256"
bash "$d/../aligned-prefill/requests.sh" "$panel" >"$tmp/all"
mm=extensions/mixed-moe
jq --slurpfile plan "$d/../input-cache/inputs.json" '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
' "$mm/plugin.json" >"$tmp/plugin.json"
(cd "$tmp"; sha256sum plugin.json) |cmp - <(grep '  plugin.json$' "$d/../aligned-prefill/binaries.sha256")
for name in candidate base; do
    rev=HEAD
    if [[ $name == base ]]; then rev=317f9c50; fi
    tree=$tmp/$name-src
    mkdir "$tree"
    git archive "$rev" "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include | tar -x -C "$tree"
    flags=()
    if [[ $name == candidate ]]; then flags=(-DMUXRT_RETAIN_EXPERTS); fi
    "$CUDA_HOME/bin/nvcc" "${flags[@]}" -std=c++17 -O3 --default-stream per-thread \
        -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
        -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
        "$tree/$mm/stream.cu" -o "$tmp/$name"
done
invoke(){
    local binary=$1
    shift
    "$tmp/$binary" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" "$@"
}
for name in candidate base; do
    invoke "$name" <"$tmp/in" >"$tmp/$name.results"
    jq -c 'del(.ms,.elapsed_ms)' "$tmp/$name.results" |
        cmp - <(gzip -dc "$d/$name.jsonl.gz"|jq -c 'del(.ms,.elapsed_ms)')
done
jq -es --slurpfile base "$tmp/base.results" -f "$d/score.jq" "$tmp/candidate.results"
for name in base candidate; do
    invoke "$name" --raw-logits <"$tmp/in" |sha256sum |cmp - "$d/$name.sha"
done
invoke candidate <"$tmp/all" >"$tmp/panel"
jq -es --slurpfile base <(gzip -dc "$d/../aligned-prefill/control.jsonl.gz") -f "$d/panel.jq" "$tmp/panel"
bash "$d/../verify-input.sh" "$model" |cmp - "$d/verified.txt"
