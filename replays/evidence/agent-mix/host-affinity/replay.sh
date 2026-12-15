#!/usr/bin/env bash
set -eu
: "${BIN27:?rc27 executable}" "${BIN28:?rc28 executable}"
: "${SMALL:?Qwen3-0.6B}" "${FLAGSHIP:?Qwen3-4B}"
T=$(cd "$(dirname "$0")/../../../benchmarks/native_stock" && pwd)
export MUXRT_LOCAL_STORAGE=reference
for arm in inherit-a compact-a compact-b inherit-b;do
 MUXRT_CPU_PLACEMENT=${arm%-*} python3 "$T/phase_bench.py" native "$BIN28" "$SMALL" "$arm.json" --repeats 2
done
for arm in compact inherit;do
 MUXRT_CPU_PLACEMENT=$arm python3 "$T/phase_bench.py" native "$BIN28" "$FLAGSHIP" "$arm.json" --repeats 3
done
MUXRT_CPU_PLACEMENT=compact python3 "$T/fused_boundaries.py" "$BIN27" "$BIN28" "$FLAGSHIP" > "boundaries.json"
