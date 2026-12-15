#!/usr/bin/env bash
# Run from the repository root with an empty output directory.
set -euo pipefail
: "${OUT:?absolute output directory}" "${BIN20:?rc20 executable}"
: "${BF16:?Qwen3-4B checkpoint}" "${PANELS:?question directory}"
: "${VLLM_PYTHON:?vLLM 0.35.0 interpreter}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
mkdir -p "$OUT"
"$VLLM_PYTHON" "$Z/bf16-output/probe.py" > "$OUT/probe.json"
for arm in align matched graph probability; do
 work="$OUT/$arm"
mkdir -p "$work"
git archive 80eb3587 extensions/dense-cuda src/platform/native/include src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast bf16-tile/fast bf16-gate/fast; do
 git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
git show 3bce7805:extensions/dense-cuda/prefill.cuh > "$work/extensions/dense-cuda/prefill.cuh"
git -C "$work" apply --unidiff-zero "$Z/bf16-rounding/rounded.diff"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
 git -C "$work" apply --unidiff-zero "$Z/bf16-output/align.diff"
 if [[ $arm != align ]]; then git -C "$work" apply --unidiff-zero "$Z/bf16-output/$arm.diff"; fi
 (cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
 python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$BF16" "$PANELS/panel.json" "$work/panel.json" \
     --split --repeats 0 --extra-panel "$PANELS/prefix.json" \
     --extra-panel "$PANELS/held-plain.json" --extra-panel "$PANELS/held-prefix.json"
 gzip -nc "$work/panel.json" > "$OUT/$arm.json.gz"
done
python3 "$T/phase_bench.py" native "$OUT/graph/bin/muxrt" "$BF16" "$OUT/graph-phase.json" --repeats 3
gzip -nc "$OUT/graph-phase.json" > "$OUT/graph-phase.json.gz"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
    -arch=compute_80 -code=compute_80 -Isrc/plugins/devices/cuda/native/include \
    "$Z/bf16-output/attention.cu" -o "$OUT/attention"
"$OUT/attention" > "$OUT/attention.csv"
