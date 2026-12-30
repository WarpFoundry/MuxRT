#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
cd "$(git rev-parse --show-toplevel)"
out=${1:?absolute output directory}
[[ $out = /* ]]
mkdir -p "$out"
flags=(-std=c++17 -O2 -Wall -Wextra -Isrc/platform/native/include
       -I"${CUPTI_ROOT:?}/include" -I"${CUDA_HOME:?}/include")
libs=("$CUPTI_ROOT/lib/libcupti.so.13" -Wl,-rpath,"$CUPTI_ROOT/lib" -l:libzstd.so.1)
c++ "${flags[@]}" "$here/test.cpp" "${libs[@]}" -o "$out/control"
c++ "${flags[@]}" -fPIC -shared "$here/bindings.cpp" "${libs[@]}" -o "$out/bind.so"
