#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected checkpoint directory' >&2;exit 2; }
root=$(realpath -e "$1")
cd "$(dirname "$0")"
tree=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
mkdir -p "$tmp/old/muxrt"
git -C "$tree" show 60ba5d6b:src/platform/native/include/muxrt/safetensors.hpp >"$tmp/old/muxrt/safetensors.hpp"
ln -s "$tree/src/platform/native/include" "$tmp/new"
for version in old new;do
    "${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror -I"$tmp/$version" measure.cpp -o "$tmp/read-$version"
done
for run in new1 old1 old2 new2;do
    nice -n 19 "$tmp/read-${run%?}" "$root"/model-*.safetensors 2>"$tmp/$run" |
        sha256sum | cmp - entries.sha256
    diff -u <(cut -d' ' -f1-4 "$run.tsv") <(cut -d' ' -f1-4 "$tmp/$run")
    awk -v run="$run" '{ms+=$5} END{print run,ms}' "$tmp/$run"
done
