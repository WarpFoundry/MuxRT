#!/usr/bin/env bash
# Use the reviewed graph worker and the four existing question files.
set -euo pipefail
: "${NATIVE:?graph CLI}" "${VLLM_PYTHON:?vLLM interpreter}" "${BF16:?Qwen3-4B}" "${PANELS:?panel directory}" "${OUT:?output directory}"
T=replays/benchmarks/native_stock
unset MUXRT_CPU_PLACEMENT
mkdir -p "$OUT/default"
collect() {
    local folder=$1 arm
    shift
    local -a cmd
    for arm in "$@"; do
        if [[ $arm == native-* ]]; then
            cmd=(native "$NATIVE")
        else
            cmd=(vllm "$VLLM_PYTHON" --vllm-dtype bfloat16 --vllm-kv-mib 288)
            if [[ $folder == "$OUT" ]]; then cmd+=(--vllm-block-size 16); fi
        fi
        python3 "$T/phase_bench.py" "${cmd[@]}" "$BF16" "$folder/$arm.json" --repeats 1 --audit-config
        gzip -nc "$folder/$arm.json" > "$folder/$arm.json.gz"
    done
}
collect "$OUT/default" external-a native-a native-b external-b
collect "$OUT" native-a external-a external-b native-b
python3 "$T/channel_bench.py" vllm "$VLLM_PYTHON" "$BF16" "$PANELS/panel.json" "$OUT/panel.json" \
    --repeats 0 --extra-panel "$PANELS/prefix.json" --extra-panel "$PANELS/held-plain.json" \
    --extra-panel "$PANELS/held-prefix.json" --vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16
gzip -nc "$OUT/panel.json" > "$OUT/panel.json.gz"
