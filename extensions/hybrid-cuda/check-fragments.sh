#!/usr/bin/env bash
# Replay incomplete tiles across live slots, including slot reuse in reverse order.
set -euo pipefail
host=${1:?host}
deployment=${2:?trial deployment with two sessions and context 1024}
panel=${3:?timing prompts}
model=$(jq -er .model "$deployment/package/muxrt_model.json")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -ce --arg model "$model" '
    [.samples[].prompt|select(length==512)] as $p |
    if ($p|unique|length)<8 then error("expected eight different prompts") else . end |
    [[16,1],[33,7],[255,5],[256,15],[384,3],[512,8],[513,11],[543,13]] |
    to_entries[] | .key as $i | .value as [$n,$cap] |
    {model:$model,id:($i|tostring),task:"generate",
     input:{input_ids:($p[$i]+$p[$i])[:$n],prefill_chunk:$cap,max_new_tokens:3,
            temperature:0,top_k:1,return_logprobs:true}}' "$panel" >"$work/requests"
jq -c '.input.prefill_chunk=512' "$work/requests" |
    "$host" stream "$deployment/deploy.json" --reuse >"$work/base"
jq -sc 'map(.trace=true)| (., (reverse|map(.id=((.id|tonumber)+8|tostring)))) | range(0;8;2) as $i | .[$i:$i+2]' "$work/requests" |
    "$host" run "$deployment/deploy.json" >"$work/pairs"
jq -es --slurpfile base "$work/base" '
    if ($base|length)!=8 or length!=16 or
       (map(.id|tonumber)|sort)!=[range(16)] or
       any(.[]; (.ok.token_ids|length)!=3 or (.ok.token_logprobs|length)!=3 or
           (any(.trace[]; .batch_width==2)|not))
    then error("incomplete two-slot run") else . end |
    {requests:length,changed:map(select(.ok!=$base[(.id|tonumber)%8].ok)|.id)}
' "$work/pairs" >"$work/report"
cat "$work/report"
jq -e '.changed==[]' "$work/report" >/dev/null
