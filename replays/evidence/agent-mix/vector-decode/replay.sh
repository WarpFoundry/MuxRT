#!/usr/bin/env bash
# Replay from the repository root on an otherwise idle CUDA device.
set -euo pipefail
: "${OUT:?fresh output directory}" "${BF16:?BF16 4B directory}" "${NVFP4:?local NVFP4 fixture}"
: "${BIN:?rc29 CLI}" "${VLLM:?vLLM Python}" "${PANELS:?channel output}"
: "${HELD:?half output}" "${THIRD:?layer-trace output}" "${FOURTH:?joint-client output}"
T=$PWD/replays/benchmarks/native_stock
mkdir -p "$OUT/bin"
cp "$BIN" "$OUT/bin/muxrt"
sh extensions/dense-cuda/build.sh "$OUT/plugins"
profile="$OUT/plugins/qk-norm"
python3 "$T/sequence_panel.py" "$BF16" "$profile/plugin.json" > "$OUT/tasks.json"
extras=()
for f in "$PANELS/prefix.json" "$HELD/held-"{plain,prefix}.json \
         "$THIRD/fresh-"{plain,prefix}.json "$FOURTH/fresh-"{plain,prefix}.json; do
    extras+=(--extra-panel "$f")
done
for mode in bf16 nvfp4; do
    model=$BF16
    if [[ $mode == nvfp4 ]]; then model=$NVFP4; fi
    cmd=(python3 "$T/channel_bench.py" native "$OUT/bin/muxrt" "$model")
    "${cmd[@]}" "$PANELS/panel.json" "$OUT/$mode-paired.json" --paired --repeats 3
    "${cmd[@]}" "$OUT/tasks.json" "$OUT/$mode-sequence.json" --sequence --repeats 0
    "${cmd[@]}" "$PANELS/panel.json" "$OUT/$mode-panel.json" --repeats 0 "${extras[@]}"
    python3 "$T/channel_bench.py" vllm "$VLLM" "$model" "$PANELS/panel.json" "$OUT/$mode-vllm.json" \
        --paired --repeats 3 --vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16 \
        --vllm-bf16-reduction observe
    python3 "$T/phase_bench.py" native "$OUT/bin/muxrt" "$model" "$OUT/$mode-native-phase.json" \
        --audit-config --repeats 2
    python3 "$T/phase_bench.py" vllm "$VLLM" "$model" "$OUT/$mode-vllm-phase.json" \
        --audit-config --repeats 2 --vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16 \
        --vllm-bf16-reduction observe
    gzip -n "$OUT/$mode-"{paired,panel,sequence,vllm,native-phase,vllm-phase}.json
done
python3 "$T/check_vector_decode.py" "$OUT"
