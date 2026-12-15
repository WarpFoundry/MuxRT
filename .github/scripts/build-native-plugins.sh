#!/bin/sh
set -eu
for extension in dense-cuda omni-cuda ddpm-cuda; do
    "extensions/$extension/build.sh" "$1"
done
