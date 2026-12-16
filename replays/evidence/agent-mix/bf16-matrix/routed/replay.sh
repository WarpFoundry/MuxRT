#!/usr/bin/env bash
# Run from the repository root with the vLLM environment activated.
# Arguments: unpacked MuxRT binary, local checkpoint directory, new results directory, optional panel seed,
# optional reference (vllm, sglang or vllm-explicit).
set -euo pipefail
binary=$(realpath "${1:?MuxRT binary}")
model=$(realpath "${2:?checkpoint}")
out=${3:?output directory}
ref=${5:-vllm}
flags=()
case "$ref" in
    vllm) hash=0ef43b78252b8960cc6ba8ee75e7901a6098a702bc9e688d6f12a23432fceb11 ;;
    sglang|vllm-explicit)
        hash=7e1644080a64ed2c6f13fc1cfd426f2a4698ab2d053538924c62ed012f1f0f33
        if [[ $ref == sglang ]]; then flags=(--sglang); else ref=vllm; fi ;;
    *) echo "unknown reference $ref" >&2; exit 2 ;;
esac
echo "$hash  $model/model.safetensors" | sha256sum -c -
mkdir "$out"
bench=replays/benchmarks/native_stock
args=(--isolate-first --width 4 --budget-mib 6144 --seed "${4:-20261217}"
      --sequence-profile extensions/dense-cuda/qk-moe/plugin.json)
export MUXRT_BENCH_VLLM_MOE_BACKEND=triton
export MUXRT_LOCAL_STORAGE=reference MUXRT_CPU_PLACEMENT=pair
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export MUXRT_CACHE="$out/cache"
export PYTHONPATH="$PWD/$bench:$PWD:${PYTHONPATH:-}"
unset MUXRT_MODEL_PLUGINS MUXRT_COOPERATIVE_YIELD
for tag in "bf16-$ref" bf16-muxrt bf16-reverse-muxrt "bf16-reverse-$ref"; do
    engine=("${flags[@]}")
    if [[ $tag == *muxrt ]]; then engine=(--binary "$binary"); fi
    python "$bench/client_burst.py" "$model" "$out/$tag.json" "${args[@]}" "${engine[@]}"
done
python "$bench/check_client_burst.py" "$out" "$model" bf16 --check-order --engine-target "${args[@]}" "${flags[@]}"
