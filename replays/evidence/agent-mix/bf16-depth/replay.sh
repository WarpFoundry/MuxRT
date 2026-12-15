#!/usr/bin/env bash
set -euo pipefail
: "${BIN28:?rc28 executable}" "${BIN29:?rc29 executable}"
: "${SMALL:?Qwen3-0.6B}" "${FLAGSHIP:?Qwen3-4B}"
root=$(cd "$(dirname "$0")/../../../.." && pwd)
T=$root/replays/benchmarks/native_stock
Z=$root/replays/evidence/agent-mix/bf16-depth
export MUXRT_LOCAL_STORAGE=reference
unset MUXRT_CPU_PLACEMENT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch=compute_80 -code=compute_80 -I"$root/src/plugins/devices/cuda/native/include" \
    -I"$root/extensions/dense-cuda" "$Z/bench.cu" -o measure
./measure > kernels.csv
python3 "$T/phase_bench.py" native "$BIN29" "$SMALL" "small.json" --repeats 4
python3 "$T/phase_bench.py" native "$BIN29" "$FLAGSHIP" "large.json" --repeats 3
python3 "$T/fused_boundaries.py" "$BIN28" "$BIN29" "$FLAGSHIP" > "boundaries.json"
python3 "$T/tile_requests.py" "$BIN28" "$BIN29" "$SMALL" > "small-abba.json"
python3 "$T/tile_requests.py" "$BIN28" "$BIN29" "$FLAGSHIP" > "large-abba.json"
