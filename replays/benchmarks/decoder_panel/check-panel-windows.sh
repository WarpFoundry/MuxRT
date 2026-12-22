#!/usr/bin/env bash
# Replay real prompts with different prefill limits and verify actual progress.
set -euo pipefail
host=${1:?host}
deployment=${2:?deployment}
questions=${3:?questions}
model=$(jq -er .model "$deployment/package/muxrt_model.json")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -ce --arg model "$model" '
    .rows[] | . as $row | (512,256,127) as $cap |
    {id:"\($row.id)-\($cap)",model:$model,task:"generate",trace:true,
     input:{input_ids:.tokens,prefill_chunk:$cap,max_new_tokens:1,
            return_logprobs:true,temperature:0,top_k:1}}' "$questions" |
    PATH=$(dirname "$host") "$host" stream "$deployment/deploy.json" --reuse >"$work/raw"
jq -es --slurpfile panel "$questions" '
    def valid:
        (.ok.token_ids | length==1 and (.[0]|type=="number" and .>=0 and floor==.)) and
        (.ok.token_logprobs | length==1 and (.[0]|type=="number" and isfinite and .<=0));
    $panel[0].rows as $rows |
    if ($rows|length)!=384 or ($rows|map(.id)|unique|length)!=384 or
       length!=1152 or any(.[];valid|not)
    then error("incomplete panel replay") else . end |
    [range(384) as $i | $rows[$i] as $row | ($row.tokens|length) as $n |
     .[3*$i].ok as $ref |
     range(3) as $j | [512,256,127][$j] as $cap | .[3*$i+$j] |
     [.trace[] | select(.phase=="prefill") | .resources.cached_tokens] as $ends |
     ([0]+$ends) as $points |
     if $n<1 or $ends[-1]!=$n or any($ends[];type!="number" or floor!=.) or
        any(range(1;($points|length)); . as $k | ($points[$k]-$points[$k-1]) | .<=0 or .>$cap)
     then error("unexpected prefill progress for \($row.id) at \($cap) ends=\($ends)") else
     {id:$row.id,cap:$cap,steps:($ends|length),changed:(.ok!=$ref)} end] |
    {requests:length,limits:(group_by(.cap)|map({cap:.[0].cap,split:map(select(.steps>1))|length})),
     changed:map(select(.changed)|{id,cap})}' "$work/raw" >"$work/report"
cat "$work/report"
jq -e '.changed==[]' "$work/report" >/dev/null
