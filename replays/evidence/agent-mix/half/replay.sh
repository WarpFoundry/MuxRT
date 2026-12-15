#!/usr/bin/env bash
# Run in a clean checkout with panel.json and prefix.json at its root.
set -euo pipefail
: "${BIN20:?absolute rc20 executable}" "${W8:?original W8 model}" "${FIT:?second W8 model}"
: "${VLLM:?vLLM python}" "${BF16:?original BF16 model}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$VLLM" "$T/check_w8_weights.py" "$BF16" "$W8" "$FIT" > weights.json

for arm in both proj kv; do
    d=$work/$arm
    mkdir -p "$d/bin"
    git archive 80eb3587 extensions/dense-cuda src/platform/native/include \
        src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |
        tar -x -C "$d"
    for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast; do
        git -C "$d" apply --unidiff-zero "$Z/$patch.diff"
    done
    git show 08409a43:extensions/dense-cuda/readout.cuh > "$d/extensions/dense-cuda/readout.cuh"
    for change in proj kv; do
        if [[ $arm == both || $arm == "$change" ]]; then
            git -C "$d" apply --unidiff-zero "$Z/half/$change.diff"
        fi
    done
    cp "$BIN20" "$d/bin/muxrt"
    (cd "$d" && sh extensions/dense-cuda/build.sh "$d/plugins")
done

"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -arch=compute_80 -code=compute_80 -O3 \
    -I"$work/both/extensions/dense-cuda" "$Z/half/expand.cu" -o "$work/expand"
"$work/expand"

for arm in both proj kv fit external original; do
    model=$W8
    engine=native
    exe=$work/$arm/bin/muxrt
    opts=()
    if [[ $arm == fit || $arm == external ]]; then model=$FIT; fi
    if [[ $arm == fit ]]; then exe=$work/both/bin/muxrt; fi
    if [[ $arm == external || $arm == original ]]; then
        engine=vllm
        exe=$VLLM
        opts=(--vllm-dtype float16)
    fi
    for style in plain quality; do
        panel=panel.json
        if [[ $style == quality ]]; then panel=prefix.json; fi
        python3 "$T/channel_bench.py" "$engine" "$exe" "$model" "$panel" "$arm-$style.json" \
            --split --repeats 1 "${opts[@]}"
        gzip -n "$arm-$style.json"
    done
done

fast=$work/both/bin/muxrt
python3 "$T/phase_bench.py" native "$fast" "$FIT" fit-phase.json
python3 "$T/phase_bench.py" vllm "$VLLM" "$FIT" external-phase.json --vllm-dtype float16
for arm in external-a fit-a fit-b external-b; do
    if [[ $arm == external-* ]]; then
        command=(vllm "$VLLM" --vllm-dtype float16)
    else
        command=(native "$fast")
    fi
    python3 "$T/channel_bench.py" "${command[@]}" "$FIT" panel.json "$arm.json" --paired --repeats 2
done
gzip -n {fit,external}-{a,b,phase}.json

if [[ -n ${DATA:-} ]]; then
    : "${BIN22:?absolute rc22 executable}"
    for style in plain prefix; do
        opts=()
        if [[ $style == plain ]]; then opts=(--plain); fi
        python3 "$T/channel_panel.py" "$DATA" "$W8" extensions/dense-cuda/qk-norm/plugin.json \
             --exclude "$Z/channel/labels.json.gz" "${opts[@]}" > "held-$style.json"
    done
    for arm in fit external bf16; do
        case $arm in
            fit) command=(native "$fast" "$FIT") ;;
            external) command=(vllm "$VLLM" "$FIT" --vllm-dtype float16) ;;
            bf16) command=(native "$BIN22" "$BF16") ;;
        esac
        for style in plain prefix; do
            python3 "$T/channel_bench.py" "${command[@]}" "held-$style.json" "held-$arm-$style.json" --repeats 0
            gzip -n "held-$arm-$style.json"
        done
    done
fi
