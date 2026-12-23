#!/bin/sh
set -eu
dest=${1:?plugins}/hybrid
blocks=$1/gated-blocks
tail_plan=-UMUXRT_MATRIX_TAILS
case "${2:-}" in
    "") prefill=-UMUXRT_TRIAL_PREFILL ;;
    --matrix-tails) prefill=-UMUXRT_TRIAL_PREFILL; tail_plan=-DMUXRT_MATRIX_TAILS ;;
    --trial-prefill) prefill=-DMUXRT_TRIAL_PREFILL ;;
    *) echo "unexpected hybrid build option" >&2; exit 2 ;;
esac
sdk=${MUXRT_CUBLAS_ROOT:-${CUDA_HOME:-/usr/local/cuda}}
nvcc=${CUDA_HOME:-/usr/local/cuda}/bin/nvcc
sm120=false
if [ -n "${MUXRT_HYBRID_ARCH:-}" ]; then
    set -- -arch="$MUXRT_HYBRID_ARCH"
    if [ "$MUXRT_HYBRID_ARCH" = sm_120 ]; then sm120=true; fi
else
    set -- -gencode arch=compute_80,code=compute_80
    if "$nvcc" -arch=sm_120 -E -x cu /dev/null >/dev/null 2>&1; then
        set -- "$@" -gencode arch=compute_120,code=sm_120
        sm120=true
    fi
fi
if [ -f "$sdk/include/cublas_v2.h" ]; then
    set -- "$@" -DMUXRT_HYBRID_CUBLAS -I"$sdk/include" -ldl
    if [ "$prefill" = -UMUXRT_TRIAL_PREFILL ] && [ "$sm120" = true ]; then
        set -- "$@" -DMUXRT_ALIGNED_PREFILL
    fi
fi
mkdir -p "$dest"
cp extensions/hybrid-cuda/plugin.json "$dest/"
# Stabilize CUDA symbols across rebuilds with different temporary directories.
if "$nvcc" --frandom-seed=hybrid-worker -E -x cu /dev/null >/dev/null 2>&1; then
    set -- "$@" --frandom-seed=hybrid-worker
fi
"$nvcc" -std=c++17 --default-stream per-thread -O3 \
    --cudart static \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include extensions/hybrid-cuda/worker.cu "$prefill" "$tail_plan" "$@" -o "$dest/worker"
strip --strip-debug "$dest/worker"
mkdir -p "$blocks"
cp extensions/hybrid-cuda/blocks.json "$blocks/plugin.json"
ln -f "$dest/worker" "$blocks/worker"
