#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 || $# == 2 ]] || { echo "expected PLUGINS [PLAN]" >&2; exit 2; }
if [[ $# == 2 ]]; then plan=$(realpath -e "$2"); fi
dest=$(realpath -m "${1:?plugins}/mixed-moe")
cd "$(dirname "$0")/../.."
mkdir -p "$dest"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch="${MUXRT_CUDA_ARCH:-sm_120}" -Isrc/platform/native/include \
    -Isrc/plugins/llm/execution/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/mixed-moe/worker.cu -o "$dest/worker"
# NVCC embeds the compiler PID in a temporary STT_FILE symbol. Strip
# file/debug records only, retaining function names for profiling.
strip --strip-debug "$dest/worker"
if [[ $# == 2 ]]; then
    jq -e --slurpfile plan "$plan" '
      if ($plan|length)!=1 or $plan[0].format!="axonmill.mixed-text.v1"
      then error("expected one mixed text plan") else
        .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
      end' extensions/mixed-moe/plugin.json >"$dest/plugin.json"
else
    cp extensions/mixed-moe/plugin.json "$dest/"
fi
