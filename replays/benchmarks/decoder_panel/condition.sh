#!/usr/bin/env bash
# Warm both engines over the full input length distribution before qualification.
# Keep this verified capture in the history for subsequent comparisons.
set -euo pipefail
bin=$(realpath -e "$1")
model=$(realpath -e "$2")
port=$3
questions=$(realpath -e "$4")
out=$5
here=$(dirname "$(realpath "$0")")
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && ! -e "$out" ]]
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
go build -o "$work/pair" "$here/loopback.go"
"$bin" import "$model" "$work/import" --context-tokens 1024 --max-sessions 1 >&2
name=$(jq -er .model "$work/import/package/muxrt_model.json")
"$work/pair" "$bin" "$work/import/deploy.json" "$name" "$port" "$questions" quality \
    "$model/tokenizer.json" >"$work/quality"
jq -e '.greedy_verified and (.samples|length)==384 and .clamps_before==.clamps_after' "$work/quality" >/dev/null
mv "$work/quality" "$out"
