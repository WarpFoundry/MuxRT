#!/bin/sh
set -eu
mkdir -p "$1/../bin"
g++ -std=c++17 -O2 src/plugins/devices/cuda/native/probe.cpp -ldl -o "$1/../bin/muxrt-cuda-probe"
if [ "${2:-full}" = graph ]; then exit 0; fi
for extension in dense-cuda hybrid-cuda omni-cuda ddpm-cuda sd15-cuda whisper-cuda; do
    "extensions/$extension/build.sh" "$1"
done
