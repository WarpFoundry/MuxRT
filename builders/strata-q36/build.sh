#!/usr/bin/env bash
# Builds the strata-q36 step program (libq36_step.so) from a Strata checkout and its position-independent build.
#
#   STRATA_SRC    Strata repository root (engine/ inside)
#   STRATA_BUILD  CMake build of engine/ configured with CMAKE_POSITION_INDEPENDENT_CODE=ON
#   CUDA_HOME     CUDA toolkit (nvcc, include/, lib64/)
#   CUDA_ARCH     e.g. 120 (default: the first visible GPU's compute capability)
#   MUXRT_INCLUDE directory holding muxrt/step_abi.h
#   OUT           output directory (default ./out)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${STRATA_SRC:?set STRATA_SRC}" "${STRATA_BUILD:?set STRATA_BUILD}" "${CUDA_HOME:?set CUDA_HOME}"
MUXRT_INCLUDE=${MUXRT_INCLUDE:-$here/../../src/platform/native/include}
OUT=${OUT:-$here/out}
if [[ -z "${CUDA_ARCH:-}" ]]; then
  CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
fi
E=$STRATA_SRC/engine
B=$STRATA_BUILD
mkdir -p "$OUT"
version=$(awk 'match($0, /STRATA_VERSION=\\?"?[0-9][0-9.]*/) { v = substr($0, RSTART, RLENGTH); sub(/.*[^0-9.]/, "", v); print v; exit }' "$B/build.ninja")
[[ -n "$version" ]] || { echo "cannot read STRATA_VERSION from $B/build.ninja" >&2; exit 1; }

defines=(-DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_PREFILL_FUSED=1
         -DSTRATA_Q36_CPU_POOL=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 "-DSTRATA_VERSION=\"$version\"")
incs=(-I"$E/include" -I"$E/third_party/strata-ggml/ggml/include" -I"$E/src/qwen35" -I"$MUXRT_INCLUDE"
      -isystem "$CUDA_HOME/include" -isystem "$CUDA_HOME/include/cccl")
lib=$CUDA_HOME/lib64

"$CUDA_HOME/bin/nvcc" -O3 -DNDEBUG -std=c++20 "--generate-code=arch=compute_$CUDA_ARCH,code=[compute_$CUDA_ARCH,sm_$CUDA_ARCH]" \
  -Xcompiler=-fPIC,-fvisibility=hidden "${defines[@]}" "${incs[@]}" -c "$here/q36_step.cu" -o "$OUT/q36_step.o"

# Every device allocation of the engine and its static libraries goes through the worker's fixed grant.
"$CUDA_HOME/bin/nvcc" -shared -Xcompiler=-fPIC "$OUT/q36_step.o" -o "$OUT/libq36_step.so" \
  -Xlinker --version-script="$here/exports.map" -Xlinker --wrap=cudaMalloc -Xlinker --wrap=cudaFree \
  -Xlinker --wrap=cudaMemGetInfo -Xlinker -z,defs -Xlinker -rpath,"$lib" -L"$lib/stubs" -L"$lib" \
  "$B/libstrata_prefill.a" "$B/libstrata_engine.a" "$lib/libcublas.so" "$lib/libcublasLt.so" "$B/libstrata_pf_own.a" \
  -lcuda "$B/libstrata_kernels.a" "$B/libstrata_core.a" "$lib/libcudart.so" -ldl -lrt "$B/libstrata_kernels_cpu.a" \
  "$B/ggml/src/libggml-cpu.a" "$B/ggml/src/libggml-base.a" -lm "$B/libstrata_quant.a" -lpthread -cudart shared

python3 "$here/manifest.py" --out "$OUT" --so libq36_step.so --strata-src "$STRATA_SRC" --strata-version "$version" \
  --cuda-arch "$CUDA_ARCH"
