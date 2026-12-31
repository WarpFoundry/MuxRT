#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
h=replays/evidence/graph-checkpoint/qwen4-fp4-local/causal-carry
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
cp -r extensions/mixed-moe "$g/native"
gzip -dc "$h/trial.patch.gz" |patch -s -d "$g/native" -p1 --fuzz=0
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX \
    -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
    -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
    -I"$g/native" "$h/splits.cu" -o "$g/splits"
"$g/splits" |cmp - "$h/splits.txt"
