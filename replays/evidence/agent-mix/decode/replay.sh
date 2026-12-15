#!/usr/bin/env bash
# Run from the repository root. Prepare the two shared W8 panels first.
set -euo pipefail
: "${BIN20:?absolute rc20 executable}" "${BIN21:?absolute rc21 executable}"
: "${BIN22:?absolute rc22 executable}"
: "${W8:?shared Qwen3-4B directory}" "${VLLM:?vLLM Python executable}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive 80eb3587 extensions/dense-cuda src/platform/native/include \
    src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |
    tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast; do
    git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
fast=$work/bin/muxrt

run_panels() {
    python3 "$T/channel_bench.py" native "$1" "$W8" panel.json "$2-plain.json" --split --repeats 1
    python3 "$T/channel_bench.py" native "$1" "$W8" prefix.json "$2-quality.json" --split --repeats 1
}
run_panels "$fast" fast
python3 "$T/phase_bench.py" native "$fast" "$W8" fast-phase.json
for run in vllm-a fast-a fast-b vllm-b; do
    if [[ $run == vllm-* ]]; then
        engine=vllm
        exe=$VLLM
    else
        engine=native
        exe=$fast
    fi
    python3 "$T/channel_bench.py" "$engine" "$exe" "$W8" panel.json "$run.json" --paired --repeats 2
done
python3 "$T/phase_bench.py" vllm "$VLLM" "$W8" external.json
python3 "$T/phase_bench.py" native "$BIN22" "$W8" rc22-phase.json
run_panels "$BIN22" rc22
python3 "$T/fused_boundaries.py" "$BIN21" "$BIN22" "$W8" > boundaries.json
gzip -n {fast,rc22}-{plain,quality,phase}.json {fast,vllm}-{a,b}.json external.json boundaries.json
