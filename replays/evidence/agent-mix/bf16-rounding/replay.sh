#!/usr/bin/env bash
# Run from a clean repository root with the four existing question panels.
set -euo pipefail
: "${BIN20:?rc20 executable}" "${BIN26:?rc26 executable}"
: "${BF16:?source model}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive 80eb3587 extensions/dense-cuda src/platform/native/include \
    src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |
    tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast bf16-tile/fast bf16-gate/fast; do
    git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
git show 3bce7805:extensions/dense-cuda/prefill.cuh > "$work/extensions/dense-cuda/prefill.cuh"
git -C "$work" apply --unidiff-zero "$Z/bf16-rounding/rounded.diff"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
panels=(--extra-panel prefix.json --extra-panel held-plain.json --extra-panel held-prefix.json)
python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$BF16" panel.json rounded-panel.json \
    --split --repeats 1 "${panels[@]}"
python3 "$T/phase_bench.py" native "$BIN26" "$BF16" rc26.json
python3 "$T/channel_bench.py" native "$BIN26" "$BF16" panel.json rc26-panel.json \
    --repeats 0 "${panels[@]}"
bash "$Z/bf16-rounding/bench.sh" > kernels.csv
gzip -n rounded-panel.json rc26.json rc26-panel.json
