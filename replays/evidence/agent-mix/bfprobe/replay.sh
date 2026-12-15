#!/usr/bin/env bash
# From a clean repository root with the four frozen question files.
set -euo pipefail
: "${BIN20:?rc20 CLI}" "${BIN22:?rc22 CLI}" "${BIN23:?rc23 CLI}"
: "${BF16:?source checkpoint}" "${MIX:?mixed checkpoint}" "${VLLM:?vLLM python}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive 80eb3587 extensions/dense-cuda src/platform/native/include \
    src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |
    tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast \
             half/proj half/kv bfprobe/mixed; do
    git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
mkdir -p "$work/bin"
fast=$work/bin/muxrt
cp "$BIN20" "$fast"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")

python3 "$T/phase_bench.py" vllm "$VLLM" "$BF16" vllm.json
python3 "$T/phase_bench.py" native "$BIN22" "$BF16" native.json
python3 "$T/phase_bench.py" vllm "$VLLM" "$MIX" external-phase.json --vllm-dtype float16
python3 "$T/phase_bench.py" native "$fast" "$MIX" mixed-phase.json
extras=(--extra-panel prefix.json --extra-panel held-plain.json --extra-panel held-prefix.json)
python3 "$T/channel_bench.py" native "$fast" "$MIX" panel.json mixed-panel.json --repeats 0 "${extras[@]}"
python3 "$T/channel_bench.py" vllm "$VLLM" "$MIX" panel.json external-panel.json --repeats 0 \
    --vllm-dtype float16 "${extras[@]}"
python3 "$T/channel_bench.py" native "$BIN23" "$MIX" panel.json rc23-panel.json \
    --split --repeats 1 "${extras[@]}"
gzip -nc "$MIX/config.json" > config.json.gz
gzip -n {native,vllm}.json {external,mixed}-phase.json {mixed,external,rc23}-panel.json
