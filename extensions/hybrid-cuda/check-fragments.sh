#!/usr/bin/env bash
# Replay incomplete tiles across live slots, including slot reuse in reverse order.
set -euo pipefail
host=${1:?host}
deployment=${2:?deployment with two sessions and context 1024}
panel=${3:?timing prompts}
[[ $# == 3 || $# == 4 ]] || exit 2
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
jq -n --slurpfile base "$work/base" --slurpfile cases "$work/requests" --slurpfile pairs "$work/pairs" '
    {base:[$base[].ok], cases:[$cases[].input|{length:(.input_ids|length),cap:.prefill_chunk}],
     pairs:[$pairs[]|{id,ok,trace:[.trace[]|{phase,batch_width,resources:{cached_tokens:.resources.cached_tokens}}]}]}
' >"$work/capture"
jq -e -f "$(dirname "$0")/check-fragments.jq" "$work/capture" >"$work/report"
if [[ $# == 4 ]]; then
    (set -C; gzip -nc "$work/capture" >"$4")
fi
cat "$work/report"
jq -e '.changed==[]' "$work/report" >/dev/null
