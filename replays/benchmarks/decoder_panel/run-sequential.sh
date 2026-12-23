#!/usr/bin/env bash
# Measure one resident checkpoint at a time against the frozen panel.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected HOST MODELS_DIR QUESTIONS NEW_OUTPUT_DIR' >&2; exit 2; }
host=$(realpath -e "$1")
models=$(realpath -e "$2")
questions=$(realpath -e "$3")
mkdir -- "$4"
out=$(realpath -e "$4")
cd "$(dirname "$0")"
base=$(realpath ../../evidence/graph-checkpoint)
ref=$base/hyperflare-bf16/direct-2b-4b
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache" CUDA_CACHE_PATH="$work/cuda"
cp loopback.go "$work/"
cd "$work"
ln -s "$questions" questions.json
ln -s "$base/hyperflare-baseline/samples.json" samples.json
patch -s -o solo.go loopback.go <"$ref/solo.patch"
sha256sum -c "$ref/client.sha256" "$ref/panels.sha256" >&2
go build -o solo solo.go
sha256sum <"$host" >"$out/host.sha256"
for size in 2 4; do
    name="Qwen3.5-${size}B"
    src=$models/$name
    (cd "$src" && sha256sum -c "$ref/checkpoint$size.sha256") >&2
    "$host" import "$src" "$work/model" --context-tokens 1024 --max-sessions 1 >&2
    sha256sum <model/package/worker >"$out/worker$size.sha256"
    ./solo "$host" "$work/model/deploy.json" "$name" "$src/tokenizer.json" \
        "$work/samples.json" "$work/questions.json" >"$out/local$size.tmp"
    mv "$out/local$size.tmp" "$out/local$size.json"
    find model -depth -delete
done
