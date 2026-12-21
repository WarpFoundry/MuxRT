#!/bin/sh
set -eu
# Calibration binds the exact worker bytes. Stabilize CUDA-generated
# symbols and omit the host object record naming nvcc's temporary file.
nvcc --frandom-seed=graph-worker -std=c++17 -O3 --default-stream per-thread -arch="${MUXRT_GRAPH_ARCH:-compute_80}" \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/graph-cuda/worker.cu -ldl -o "${1:?output worker path}"
strip --strip-debug "$1"
