#!/usr/bin/env bash
# Run from the repository root with both engines on the same GPU.
set -euo pipefail
: "${OUT:?fresh output directory}" "${MODEL:?compressed Qwen3-4B directory}"
: "${BIN:?native-chat CLI}" "${VLLM:?vLLM Python}" "${PANEL:?channel panel.json}"
T=$PWD/replays/benchmarks/native_stock
mkdir -p "$OUT/bin"
cp "$BIN" "$OUT/bin/muxrt"
sh extensions/dense-cuda/build.sh "$OUT/plugins"
profile="$OUT/plugins/qk-norm"
python3 -m tests.plugins.native_nvfp4 "$profile/worker" "$MODEL"
python3 "$T/sequence_panel.py" "$MODEL" "$profile/plugin.json" > "$OUT/tasks.json"
for engine in native vllm; do
    command=("$OUT/bin/muxrt")
    extra=()
    if [[ $engine == vllm ]]; then
        command=("$VLLM")
        extra=(--vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16 --vllm-bf16-reduction observe)
    fi
    run=(python3 "$T/channel_bench.py" "$engine" "${command[@]}" "$MODEL")
    "${run[@]}" "$PANEL" "$OUT/$engine-paired.json" --paired --repeats 3 "${extra[@]}"
    "${run[@]}" "$PANEL" "$OUT/$engine-panel.json" --repeats 0 "${extra[@]}"
    "${run[@]}" "$OUT/tasks.json" "$OUT/$engine-sequence.json" --sequence --repeats 0 "${extra[@]}"
    gzip -n "$OUT/$engine-"{paired,panel,sequence}.json
done
python3 "$T/check_nvfp4.py" "$OUT" "$MODEL" "$profile/plugin.json"
