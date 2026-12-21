#!/bin/sh
set -eu
# Calibration binds the exact worker bytes. Stabilize CUDA-generated
# symbols and omit the host object record naming nvcc's temporary file.
case "${MUXRT_GRAPH_RMS_PARTIALS:-2}" in
    1) reduction=-DMUXRT_BF16_RMS_PARTIALS=1 ;;
    2) reduction= ;;
    *) echo "MUXRT_GRAPH_RMS_PARTIALS must be 1 or 2" >&2; exit 2 ;;
esac
nvcc ${reduction:+"$reduction"} --frandom-seed=graph-worker -std=c++17 -O3 --default-stream per-thread -arch="${MUXRT_GRAPH_ARCH:-compute_80}" \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/graph-cuda/worker.cu -ldl -o "${1:?output worker path}"
strip --strip-debug "$1"
