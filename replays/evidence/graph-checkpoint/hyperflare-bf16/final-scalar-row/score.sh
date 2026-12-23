#!/usr/bin/env bash
set -euo pipefail
host=$(realpath -e "$1")
src=$(realpath -e "$2")
panels=$(realpath -e "$3")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache MUXRT_LOCAL_STORAGE=reference
"$host" import "$src" "$work/model" --context-tokens 1024 --max-sessions 1 >&2
name=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -c --arg name "$name" '.rows[]|{id:(.id|tostring),model:$name,task:"generate",
    input:{input_ids:.tokens,max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}}' \
    "$panels"/{questions,holdout}.json >"$work/in"
"$host" stream "$work/model/deploy.json" --reuse <"$work/in" |
    jq -ces --slurpfile req "$work/in" '
    if length!=768 or any(.[];(.ok.token_ids|length)!=1 or (.ok.token_logprobs|length)!=1)
    then error("incomplete scores") else
    to_entries | map([($req[.key].id|tonumber),.value.ok.token_ids[0],.value.ok.token_logprobs[0]]) end' | gzip -n
