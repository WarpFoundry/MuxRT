#!/usr/bin/env bash
# Run from the repository root with the shared W8 panels already prepared.
set -euo pipefail
: "${BIN20:?absolute rc20 CLI path}" "${W8:?shared Qwen3-4B directory}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
for arm in kv projection rounded tile corrected; do
    work=$(mktemp -d)
    git archive 80eb3587 extensions/dense-cuda src/platform/native/include \
        src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |
        tar -x -C "$work"
    args=()
    case "$arm" in
        kv) args=(--exclude=extensions/dense-cuda/ops.cuh --exclude=extensions/dense-cuda/channel_prefill.cuh) ;;
        projection) args=(--include=extensions/dense-cuda/ops.cuh --include=extensions/dense-cuda/channel_prefill.cuh) ;;
    esac
    git -C "$work" apply --unidiff-zero "${args[@]}" "$Z/occupancy/bf16-kv.diff"
    if [[ $arm == tile || $arm == corrected ]]; then
        git -C "$work" apply --unidiff-zero "$Z/precision/tile.diff"
    fi
    if [[ $arm == rounded || $arm == corrected ]]; then
        git -C "$work" apply --unidiff-zero "$Z/precision/$arm.diff"
    fi
    mkdir -p "$work/bin"
    cp "$BIN20" "$work/bin/muxrt"
    (cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
    python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$W8" panel.json "$arm-plain.json" --split --repeats 1
    python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$W8" prefix.json "$arm-quality.json" --split --repeats 1
    gzip -n "$arm-plain.json" "$arm-quality.json"
done
