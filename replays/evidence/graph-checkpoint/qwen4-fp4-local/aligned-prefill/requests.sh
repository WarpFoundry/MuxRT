#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]]
panel=$(realpath -e "$1")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$tmp/input"
gzip -dc ../input-cache/inputs1.jsonl.gz |
    jq -sc 'unique_by(.prompt|length)[]|{input_ids:.prompt,max_new_tokens:16,step:512}' >"$tmp/bench"
{ for i in {1..7}; do cat "$tmp/bench"; done; cat "$tmp/input"; } >"$tmp/all"
(cd "$tmp"; sha256sum input bench all) | cmp - <(awk '$2=="input" || $2=="bench" || $2=="all"' binaries.sha256)
cat "$tmp/all"
