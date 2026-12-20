#!/usr/bin/env bash
# Development replay only. Use a fresh output directory and local checkpoints.
set -euo pipefail
app=$(realpath "${1:?expected unpacked distribution}")
models=$(realpath "${2:?expected model directory}")
out=${3:?expected new evidence directory}
mkdir "$out"
out=$(realpath "$out")
bench=replays/benchmarks/native_stock
export MUXRT_MODEL_PLUGINS="$app/plugins"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
export MUXRT_CACHE=${MUXRT_CACHE:-"$work/cache"}
cargo build --locked --release -p muxrt --no-default-features --example stream_input
g++ -std=c++17 -O3 -fopenmp -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include extensions/dense-cuda/tests/reference.cpp -o "$work/reference"
(cd "$models" && sha256sum -c -) < replays/evidence/native-multi/checkpoints.sha256
for name in SmolLM2-135M-Instruct Qwen3-0.6B Qwen3-4B; do
    dir="$out/$name"
    mkdir "$dir"
    profile=qk-norm
    extra=()
    if [[ $name == SmolLM2-135M-Instruct ]]; then
        profile=plain
        extra+=(--retokenize-from "$models/Qwen3-0.6B/tokenizer.json")
    fi
    for i in prime 1 2 3; do
        for engine in vllm native; do
            id=v$i
            if [[ $engine == native ]]; then id=a$i; fi
            python3 "$bench/compare.py" "$engine" "$models/$name" "$work/$id.json" \
                --muxrt "$app/bin/muxrt" "${extra[@]}"
            if [[ $i != prime ]]; then gzip -nc "$work/$id.json" > "$dir/$id.json.gz"; fi
        done
    done
    OMP_NUM_THREADS=8 python3 "$bench/oracle.py" --earliest "$work/reference" "$models/$name" \
        "$app/plugins/$profile/plugin.json" "$dir/a1.json.gz" "$dir/v1.json.gz" > "$dir/earliest.json"
done
python3 "$bench/shared.py" "$app/bin/muxrt" "$models" "$out"/*/a1.json.gz > "$out/shared.json"
python3 "$bench/qualify.py" "$out" > "$out/summary.json"
cat "$out/summary.json"
