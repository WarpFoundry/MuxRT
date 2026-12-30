#!/usr/bin/env bash
# Keep diagnostics separate from the checkout and installed packages.
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected NEW_PLUGIN_DIRECTORY' >&2;exit 2; }
plugins=$(realpath -m "$1")
[[ ! -e $plugins ]] || { echo 'destination exists' >&2;exit 2; }
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
tree=$(git rev-parse --show-toplevel)
mm=extensions/mixed-moe
git -C "$tree" archive 71850b1b "$mm" src/platform/native/include \
    src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include |
    tar -x -C "$tmp"
gzip -dc hybrid.patch.gz | (cd "$tmp";git apply -)
cp delta_tile.cuh check-tile.cu "$tmp/$mm/"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -arch=sm_120 -I"$tmp/src/platform/native/include" "$tmp/$mm/check-tile.cu" -o "$tmp/check"
"$tmp/check" | cmp - check.tsv
bash "$tmp/$mm/build.sh" "$plugins" ../dynamic-preload/preload.json
test "$(sha256sum <"$plugins/mixed-moe/worker"|cut -d' ' -f1)" = \
    "$(awk '$2=="tiled/package/worker"{print $1}' binaries.sha256)"
