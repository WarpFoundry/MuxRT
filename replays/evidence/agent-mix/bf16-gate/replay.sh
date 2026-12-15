#!/usr/bin/env bash
# Run from a clean repository root with the four existing question panels.
set -euo pipefail
: "${BIN20:?rc20 executable}" "${BIN25:?rc25 executable}"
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
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
: "${VLLM_PYTHON:?Python environment with vLLM 0.35.0}"
select_worker() {
    case "$arm" in
        fast) cmd=(native "$work/bin/muxrt");;
        external) cmd=(vllm "$VLLM_PYTHON");;
        rc25) cmd=(native "$BIN25");;
    esac
}
for arm in fast external rc25; do
    select_worker
    python3 "$T/phase_bench.py" "${cmd[@]}" "$BF16" "$arm.json"
done
for arm in fast external rc25; do
    select_worker
    python3 "$T/channel_bench.py" "${cmd[@]}" "$BF16" panel.json "$arm-panel.json" \
        --split --repeats 1 --extra-panel prefix.json --extra-panel held-plain.json --extra-panel held-prefix.json
done
git -C "$work" apply --unidiff-zero "$Z/bf16-gate/wide.diff"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
python3 "$T/phase_bench.py" native "$work/bin/muxrt" "$BF16" wide.json
gzip -n wide.json {rc25,external,fast}{,-panel}.json
