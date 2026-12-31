#!/usr/bin/env bash
# Compare the entire vocabulary at every generated position against a fresh session.
set -euo pipefail
[[ $# == 2 ]] || { echo "expected MODEL LAYOUT" >&2; exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
cd "$(dirname "$0")/../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
d=$e/matrix-history
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader |sed -n 1p)
verify(){ bash "$e/verify-input.sh" "$model" |cmp - "$e/first-mix/verified.txt"; }
verify
bash "$mm/build.sh" --uniform-matrix "$g/plugins" "$e/pinned-preload/plan.json"
bash "$mm/check-plan.sh" "$g/plugins" "$model"
cp "$g/plugins/mixed-moe/plugin.json" "$g/uniform.json"
bash "$d/inputs.sh" >"$g/requests"
(cd "$g"; sha256sum requests uniform.json) |cmp - "$d/inputs.sha256"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -DMUXRT_EXPERIMENTAL_MATRIX -DMUXRT_UNIFORM_MATRIX \
    -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    -Isrc/plugins/llm/execution/native/include "$mm/stream.cu" -o "$g/stream"
systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 \
    "$g/stream" "$model" "$layout" --execution "$g/uniform.json" "$gpu" <"$g/requests" >"$g/result"
report(){ jq -esc --slurpfile requests "$g/requests" -f "$d/check-history.jq"; }
report <"$g/result" >"$g/report"
gzip -dc "$d/strict.jsonl.gz" |report |cmp - "$g/report"
verify
jq '{requests:length,positions:map(.[2])|add,scores:map(.[2]*.[3])|add}' "$g/report"
