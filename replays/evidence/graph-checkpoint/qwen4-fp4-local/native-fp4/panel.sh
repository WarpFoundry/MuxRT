#!/usr/bin/env bash
# Native A16 replay with an exact digest of development scores.
set -euo pipefail
[[ $# == 6 ]] || { echo "expected STREAM MODEL LAYOUT PLUGIN_JSON PANEL_DIR OUTPUT_DIR" >&2;exit 2; }
here=$(dirname "$(realpath "$0")")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
mkdir -p "$6"
c++ -O2 -std=c++17 "$here/scores.cpp" -o "$tmp/scores"
jq -ec 'if (.rows|length)!=384 then error("panel") else .rows[]|{input_ids:.tokens,max_new_tokens:1,step:512} end' \
    "$5/questions.json" "$5/holdout.json" |
    "$1" "$2" "$3" --execution "$4" "$gpu" --raw-logits |
    "$tmp/scores" "$tmp/picks" | sha256sum >"$tmp/full.sha256"
cmp "$tmp/full.sha256" "$here/../projection-span/full.sha256"
jq -n --slurpfile picks "$tmp/picks" --slurpfile dev "$5/questions.json" --slurpfile hold "$5/holdout.json" '
    ($dev[0].rows+$hold[0].rows) as $rows |
    if ($picks|length)!=768 then error("missing results") else
    [range(768) as $i | [$rows[$i].id,$picks[$i]]] end' >"$tmp/answers.json"
jq -en --slurpfile answers "$tmp/answers.json" --slurpfile dev "$here/../routed-batches/questions-tokens.json" \
    --slurpfile hold "$here/../routed-batches/holdout-tokens.json" '
    $answers[0]==(($dev[0].rows+$hold[0].rows)|map([.[0],.[3]]))' >/dev/null
cp "$tmp"/{full.sha256,answers.json} "$6/"
