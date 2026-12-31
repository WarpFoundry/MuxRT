#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT OBSERVED_TRACE' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
trace=$(realpath -e "$3")
cd "$(dirname "$0")"
[[ $(sha256sum <"$layout"|cut -d' ' -f1) == fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb ]]
[[ $(sha256sum <"$trace"|cut -d' ' -f1) == $(awk '$2=="values1"{print $1}' files.sha256) ]]
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for name in A_log dt_bias;do
    read -r shard offset < <(jq -er --arg key "model.language_model.layers.0.linear_attn.$name" '
        .tensors[$key]|select(.dtype=="BF16" and .shape==[32] and .bytes==64)|[.shard,.offset]|@tsv' "$layout")
    dd if="$model/$shard" bs=1 skip="$offset" count=64 status=none >"$tmp/$name"
done
g++ -std=c++17 -Wall -Wextra -O3 -ffp-contract=off blocks.cpp -o "$tmp/blocks"
"$tmp/blocks" "$tmp/A_log" "$tmp/dt_bias" <"$trace"
