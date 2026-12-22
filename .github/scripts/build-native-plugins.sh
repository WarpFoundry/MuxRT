#!/bin/sh
set -eu
mkdir -p "$1/../bin"
g++ -std=c++17 -O2 src/plugins/devices/cuda/native/probe.cpp -ldl -o "$1/../bin/muxrt-cuda-probe"
if [ "${2:-full}" = graph ]; then exit 0; fi
extensions="dense-cuda hybrid-cuda"
if [ "${2:-full}" = full ]; then
    extensions="$extensions omni-cuda ddpm-cuda sd15-cuda whisper-cuda"
fi
for extension in $extensions; do
    "extensions/$extension/build.sh" "$1"
done
