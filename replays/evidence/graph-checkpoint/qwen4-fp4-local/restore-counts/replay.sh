#!/usr/bin/env bash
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
bash "$d/requests.sh" "$panel" >"$tmp/in"
sha256sum <"$tmp/in" | cmp - "$d/requests.sha256"
bash "$d/../verify-input.sh" "$model" | cmp - "$d/../aligned-prefill/verified.txt"
mm=extensions/mixed-moe
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
    -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
    "$mm/stream.cu" -o "$tmp/stream"
jq --slurpfile plan "$d/../input-cache/inputs.json" '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
' "$mm/plugin.json" >"$tmp/plugin.json"
(cd "$tmp"; sha256sum plugin.json) | cmp - <(grep '  plugin.json$' "$d/../aligned-prefill/binaries.sha256")
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
"$tmp/stream" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" <"$tmp/in" >"$tmp/output"
bash "$d/../verify-input.sh" "$model" | cmp - "$d/../aligned-prefill/verified.txt"
jq -es --slurpfile plan "$d/../input-cache/inputs.json" \
    --slurpfile control <(gzip -dc "$d/../aligned-prefill/control.jsonl.gz") -f "$d/report.jq" "$tmp/output"
jq -c 'del(.ms,.elapsed_ms)' "$tmp/output" | cmp - <(gzip -dc "$d/results.jsonl.gz"|jq -c 'del(.ms,.elapsed_ms)')
