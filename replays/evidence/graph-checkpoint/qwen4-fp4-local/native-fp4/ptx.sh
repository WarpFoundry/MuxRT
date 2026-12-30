#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for arch in 120 120a;do
    "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -arch=compute_"$arch" \
        -ptx convert.cu -o "$tmp/$arch.ptx"
    grep -E 'target |cvt.rn.f16x2.e2m1x2' "$tmp/$arch.ptx"
done
grep -Fq cvt.rn.f16x2.e2m1x2 "$tmp/120a.ptx"
if grep -Fq cvt.rn.f16x2.e2m1x2 "$tmp/120.ptx";then exit 1;fi
