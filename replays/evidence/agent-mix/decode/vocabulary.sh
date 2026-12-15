#!/usr/bin/env bash
# Run from the repository root with W8 pointing at the shared checkpoint.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch=compute_80 -code=compute_80 -Isrc/plugins/devices/cuda/native/include \
    -Iextensions/dense-cuda replays/benchmarks/native_stock/readout_bench.cu -o "$tmp/bench"
python3 - "${W8:?shared Qwen3-4B directory}" <<'PY' | "$tmp/bench"
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
key = "model.embed_tokens.weight"
index = json.loads((root/"model.safetensors.index.json").read_text())
with (root/index["weight_map"][key]).open("rb") as f:
    size = int.from_bytes(f.read(8),"little")
    tensor = json.loads(f.read(size))[key]
    if tensor["shape"] != [151936,2560] or tensor["dtype"] != "BF16":
        raise ValueError("unexpected vocabulary")
    start, end = tensor["data_offsets"]
    f.seek(8+size+start)
    for offset in range(start,end,2**20):
        sys.stdout.buffer.write(f.read(min(2**20,end-offset)))
PY
