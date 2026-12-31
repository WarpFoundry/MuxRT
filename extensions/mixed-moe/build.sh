#!/usr/bin/env bash
set -euo pipefail
flags=()
mode=
# CUDA 13 emits the hardware E2M1 pair conversion for the 120a image.
# Keep the original target for the separately validated gate experiment.
arch=${MUXRT_CUDA_ARCH:-sm_120a}
target=(-arch="$arch")
if [[ ${1:-} == --retain-experts ]]; then
    shift
    [[ $# == 2 ]] && jq -e '.routing.preload_experts==true' "$2" >/dev/null ||
        { echo 'expert retention requires a preloaded plan' >&2; exit 2; }
    flags+=(-DMUXRT_RETAIN_EXPERTS)
fi
if [[ ${1:-} == --experimental-matrix || ${1:-} == --uniform-matrix ]]; then
    mode=${1#--}
    if [[ $mode == uniform-matrix ]]; then flags+=(-DMUXRT_UNIFORM_MATRIX); fi
    shift
    [[ $arch == sm_120a ]] || { echo "matrix mode requires sm_120a" >&2; exit 2; }
    flags+=(-DMUXRT_EXPERIMENTAL_MATRIX)
    # Block-scale MMA has no generic compute_120 fallback.
    target=(-gencode arch=compute_120a,code=sm_120a)
    echo "Experimental matrix mode changes rounding and routing ties. Accuracy parity is unverified." >&2
elif [[ ${1:-} == --experimental-gate-replay ]]; then
    shift
    arch=${MUXRT_CUDA_ARCH:-sm_120}
    target=(-arch="$arch")
    [[ $arch == sm_120 ]] || { echo 'gate replay requires sm_120' >&2;exit 2; }
    flags+=(-DMUXRT_EXPERIMENTAL_GATE_REPLAY)
    mode=experimental-gate-replay
    echo 'Experimental BF16 gate replay uses an estimated rounding margin.' >&2
fi
[[ $# == 1 || $# == 2 ]] || { echo "expected [--retain-experts | --experimental-matrix | --uniform-matrix | --experimental-gate-replay] PLUGINS [PLAN]" >&2; exit 2; }
if [[ $# == 2 ]]; then plan=$(realpath -e "$2"); fi
dest=$(realpath -m "${1:?plugins}/mixed-moe")
cd "$(dirname "$0")/../.."
mkdir -p "$dest"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 "${flags[@]}" --default-stream per-thread -O3 \
    "${target[@]}" -Isrc/platform/native/include \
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
# Keep the numerical policy separate from the unmodified AxonMill plan.
if [[ -n $mode ]]; then
    jq --arg mode "$mode" '.compute_mode=$mode' "$dest/plugin.json" >"$dest/plugin.json.tmp"
    mv "$dest/plugin.json.tmp" "$dest/plugin.json"
fi
