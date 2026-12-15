#!/usr/bin/env bash
# Run from the repository root with the existing four development panels.
set -euo pipefail
: "${BIN26:?rc26 executable}" "${BIN27:?rc27 executable}" "${VLLM_PYTHON:?vLLM environment}"
: "${SMALL:?Qwen3-0.6B}" "${FLAGSHIP:?Qwen3-4B}"
T=replays/benchmarks/native_stock
Z=replays/evidence/agent-mix/cuda-policy
bash "$Z/bench.sh" > kernels.csv
python3 "$T/phase_bench.py" native "$BIN26" "$SMALL" rc26.json
python3 "$T/phase_bench.py" native "$BIN27" "$SMALL" rc27.json
python3 "$T/phase_bench.py" native "$BIN27" "$FLAGSHIP" flagship.json
python3 "$T/phase_bench.py" vllm "$VLLM_PYTHON" "$SMALL" matched.json --vllm-kv-mib 224
for arm in rc26 rc27 matched; do
    extra=()
    case "$arm" in
        rc26) runner=(native "$BIN26");;
        rc27) runner=(native "$BIN27");;
        matched) runner=(vllm "$VLLM_PYTHON"); extra=(--vllm-kv-mib 224);;
    esac
    python3 "$T/channel_bench.py" "${runner[@]}" "$SMALL" panel.json "$arm-panel.json" \
        --split --repeats 1 --extra-panel prefix.json --extra-panel held-plain.json \
        --extra-panel held-prefix.json "${extra[@]}"
done
gzip -n {rc26,rc27,matched}{,-panel}.json flagship.json
