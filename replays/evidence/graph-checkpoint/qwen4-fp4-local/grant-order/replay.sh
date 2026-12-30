#!/usr/bin/env bash
# Standalone numeric replay, independent of service latency measurements.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected CHECKPOINT LAYOUT PANEL_DIR GPU_UUID' >&2; exit 2; }
root=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
bash "$here/../verify-input.sh" "$root" >&2
bash "$here/requests.sh" "$panel" >"$tmp/requests"
jq --slurpfile plan "$here/../routed-batches/a16.json" '
   .execution=($plan[0]|del(.source_sha256))|.source_sha256=$plan[0].source_sha256' \
   extensions/mixed-moe/plugin.json >"$tmp/plugin.json"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -arch="${MUXRT_CUDA_ARCH:-sm_120}" -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/mixed-moe/stream.cu -o "$tmp/stream"
"$tmp/stream" "$root" "$layout" --execution "$tmp/plugin.json" "$4" <"$tmp/requests" >"$tmp/result"
bash "$here/../verify-input.sh" "$root" >&2
jq -ecs --slurpfile req "$tmp/requests" -f "$here/join.jq" "$tmp/result"
