#!/bin/sh
set -eu
bin=$(dirname "$1")/bin
mkdir -p "$bin"
g++ -std=c++17 -O2 src/plugins/devices/cuda/native/probe.cpp -ldl -o "$bin/muxrt-cuda-probe"
if [ "${2:-full}" != trial ]; then mkdir -p "$1"; fi
if [ "${2:-full}" = graph ]; then exit 0; fi
if [ "${2:-full}" = trial ]; then
    # The trial suite creates a fresh plugin directory and checks both
    # recurrence entry points in the very worker that will ship in the test archive.
    bash extensions/hybrid-cuda/trials/build.sh "$1"
    extensions/dense-cuda/build.sh "$1"
    exit 0
fi
extensions="dense-cuda hybrid-cuda"
if [ "${2:-full}" = full ]; then
    extensions="$extensions omni-cuda ddpm-cuda sd15-cuda whisper-cuda"
fi
for extension in $extensions; do
    "extensions/$extension/build.sh" "$1"
done
