#!/bin/sh
set -eu
[ "$#" -eq 1 ] || { echo "usage: build.sh PLUGIN_ROOT" >&2; exit 2; }
out=${1:?expected plugin root}/ddpm
mkdir -p "$out"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -arch=compute_80 -code=compute_80 \
  --cudart static -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  extensions/ddpm-cuda/worker.cu -o "$out/worker"
cp extensions/ddpm-cuda/plugin.json "$out/plugin.json"
