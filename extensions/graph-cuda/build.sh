#!/bin/sh
set -eu
nvcc -std=c++17 -O3 --default-stream per-thread -arch="${MUXRT_GRAPH_ARCH:-compute_80}" \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/graph-cuda/worker.cu -ldl -o "${1:?output worker path}"
