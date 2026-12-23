#!/usr/bin/env bash
# Run after run-suite.sh. Provide vllm on PATH in an isolated benchmark environment.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
host=$(realpath -e "$1")
client=$(realpath -e "$2")
models=$(realpath -e "$3")
ref=$(realpath -e "$4")
questions=$(realpath -e "$5")
original=$(realpath -e "$6")
out=$(realpath -e "$7")
shift 7
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
go build -o "$work/stream" "$here/reference/stream.go"
jq -c '.samples |= map(.prompt |= map(1024+(.%45000)))' "$ref" >"$work/tokens"
for name in "$@";do
    [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]]
    dir="$out/$name"
    model="$models/$name"
    (cd "$model"; sha256sum -c "$dir/checkpoint.sha256")
    test "$(sha256sum "$host"|cut -d' ' -f1)" = "$(jq -er .host_sha256 "$dir/first.json")"
    bash "$here/device.sh" "$host" "$model" "$work/tokens" 2 >"$work/device"
    "$client" --prepare-quality "$original" "$model/tokenizer.json" "$questions" >"$work/panel"
    opts=()
    if [[ $name == Qwen3.5-* ]];then opts+=(--language-model-only --mamba-ssm-cache-dtype float32);fi
    bash "$here/reference/serve.sh" "$model" "$work/panel" "$ref" "$work/raw" "$work/stream" "${opts[@]}"
    bash "$here/reference/score.sh" "$work/panel" "$work/raw" >"$work/peer"
    jq -es --arg model "$name" -f "$here/matrix.jq" "$dir"/{first,repeat,quality}.json \
        "$work/peer" "$work/device" "$dir"/context-*.json >"$work/summary"
    for item in device peer summary;do mv "$work/$item" "$dir/$item.json";done
done
