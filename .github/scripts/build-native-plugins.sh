#!/bin/sh
set -eu
for extension in dense-cuda omni-cuda ddpm-cuda sd15-cuda whisper-cuda; do
    "extensions/$extension/build.sh" "$1"
done
