#!/usr/bin/env bash
# Run from a clean repository root with the four existing question panels.
set -euo pipefail
: "${BIN20:?rc20 executable}" "${BIN24:?rc24 executable}"
: "${BF16:?source model}" "${MIX:?sensitivity-selected mixed model}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive 80eb3587 extensions/dense-cuda src/platform/native/include \
    src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |
    tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast bf16-tile/fast; do
    git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
git show 51b4f26b:extensions/dense-cuda/prefill.cuh > "$work/extensions/dense-cuda/prefill.cuh"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
bash "$Z/bf16-tile/bench.sh" > kernels.csv
python3 "$T/phase_bench.py" native "$BIN24" "$BF16" rc24.json
python3 "$T/channel_bench.py" native "$BIN24" "$MIX" panel.json rc24-panel.json \
    --split --repeats 1 --extra-panel prefix.json --extra-panel held-plain.json --extra-panel held-prefix.json
python3 "$T/phase_bench.py" native "$work/bin/muxrt" "$BF16" fast.json
gzip -n {rc24,rc24-panel,fast}.json
