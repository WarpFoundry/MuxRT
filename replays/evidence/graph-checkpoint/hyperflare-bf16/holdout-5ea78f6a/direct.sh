#!/usr/bin/env bash
# Capture direct imports on the identical solo protocol as the two graph paths.
set -euo pipefail
host=$(realpath -e "${1:?installed muxrt}")
models=$(realpath -e "${2:?model root}")
questions=$(realpath -e "${3:?holdout.json}")
out=$(realpath -m "${4:?new directory}")
here=$(dirname "$(realpath -e "$0")")
ref=$here/../direct-2b-4b
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache CUDA_CACHE_PATH=$work/cuda
cd "$work"
cp "$questions" questions.json
cp "$here/../../hyperflare-baseline/samples.json" samples.json
grep '  samples\.json$' "$ref/panels.sha256" | sha256sum --quiet -c -
jq -er '.panel_sha256+"  questions.json"' "$here/labels.json" | sha256sum --quiet -c -
bash "$ref/prepare-client.sh" "$work"
go build -trimpath -o solo solo.go
mkdir "$out"
for n in 2 4; do
    src=$models/Qwen3.5-${n}B
    (cd "$src"; sha256sum --quiet -c "$ref/checkpoint$n.sha256")
    "$host" import "$src" "$work/$n" --context-tokens 1024 --max-sessions 1 >&2
    name=$(jq -er .model "$n/package/muxrt_model.json")
    for file in "$host" "$n/package/worker"; do sha256sum <"$file"|cut -d' ' -f1; done >tools
    expected=$here/../installed-graphs-5ea78f6a/$n/tools.sha256
    sed -n '1p;3p' "$expected" | cut -d' ' -f1 | cmp - tools
    ./solo "$host" "$work/$n/deploy.json" "$name" "$src/tokenizer.json" samples.json questions.json >"$n.json"
    gzip -nc "$n.json" >"$out/$n.json.gz"
done
