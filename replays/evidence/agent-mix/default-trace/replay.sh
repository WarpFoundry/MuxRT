#!/usr/bin/env bash
# Run from the repository root on the reference RTX 5060 Ti.
set -euo pipefail
: "${OUT:?absolute output directory}" "${VLLM_PYTHON:?vLLM 0.35.0 interpreter}" "${BF16:?Qwen3-4B}"
Z=$PWD/replays/evidence/agent-mix
T=$PWD/replays/benchmarks/native_stock
mkdir -p "$OUT/reference"
sed 's/Full/Observe/g' "$Z/layer-trace/capture.py" > "$OUT/capture.py"
sed '/control=run()/a\    print(llm.collective_rpc("reduction_profile"))' "$Z/layer-trace/sample.py" > "$OUT/sample.py"
export PYTHONPATH="$OUT:$T${PYTHONPATH:+:$PYTHONPATH}"
"$VLLM_PYTHON" "$OUT/sample.py" "$BF16" "$OUT/reference"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -arch=compute_80 -code=compute_80 \
    -shared -Xcompiler=-fPIC -Isrc/plugins/devices/cuda/native/include \
    "$Z/default-trace/attention.cu" -o "$OUT/attention.so"
"$VLLM_PYTHON" "$Z/default-trace/attention.py" "$OUT"
