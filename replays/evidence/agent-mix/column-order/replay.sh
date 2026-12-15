#!/usr/bin/env bash
# Run at the repository root with the Qwen3-4B checkpoint and four question panels.
set -euo pipefail
: "${OUT:?empty absolute directory}" "${BIN20:?rc20 CLI}" "${BF16:?Qwen3-4B}"
: "${PANELS:?panel directory}" "${VLLM_PYTHON:?vLLM 0.35.0 interpreter}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
folder=$Z/column-order
export PYTHONPATH="$PWD/$T${PYTHONPATH:+:$PYTHONPATH}"
unset MUXRT_CPU_PLACEMENT
mkdir -p "$OUT"
work="$OUT/native"
mkdir -p "$work"
git archive 80eb3587 extensions/dense-cuda src/platform/native/include src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast bf16-tile/fast bf16-gate/fast; do
 git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
git show 3bce7805:extensions/dense-cuda/prefill.cuh > "$work/extensions/dense-cuda/prefill.cuh"
git -C "$work" apply --unidiff-zero "$Z/bf16-rounding/rounded.diff"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
for patch in align graph; do
    git -C "$work" apply --unidiff-zero "$Z/bf16-output/$patch.diff"
done
panels=(--extra-panel "$PANELS/prefix.json" --extra-panel "$PANELS/held-plain.json" --extra-panel "$PANELS/held-prefix.json")
for arm in span ordered; do
    git -C "$work" apply --unidiff-zero "$folder/$arm.diff"
    (cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
    python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$BF16" "$PANELS/panel.json" "$OUT/$arm-panel.json" --split --repeats 0 "${panels[@]}"
done
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iextensions/dense-cuda -shared -Xcompiler=-fPIC "$folder/probe.cu" -o "$OUT/probe.so"
"$VLLM_PYTHON" "$folder/probe.py" "$BF16" "$OUT/probe.so" > "$OUT/probe.json"
"$VLLM_PYTHON" "$folder/probe.py" "$BF16" "$OUT/probe.so" --full > "$OUT/full.json"
opts=(--vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16)
python3 "$T/channel_bench.py" vllm "$VLLM_PYTHON" "$BF16" "$PANELS/panel.json" "$OUT/full-panel.json" --repeats 0 "${panels[@]}" "${opts[@]}" --vllm-bf16-reduction full
for arm in observe ordered full; do
    cmd=(vllm "$VLLM_PYTHON" "${opts[@]}" --vllm-bf16-reduction "$arm")
    if [[ $arm == ordered ]]; then cmd=(native "$work/bin/muxrt"); fi
    python3 "$T/phase_bench.py" "${cmd[@]}" "$BF16" "$OUT/$arm-phase.json" --audit-config --repeats 1
done
gzip -n "$OUT"/*-{panel,phase}.json
