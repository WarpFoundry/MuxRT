#!/usr/bin/env bash
# Check a deployed trial worker against its unsplit prefill in the same session pool.
set -euo pipefail
host=${1:?host}
deployment=${2:?deployment directory}
panel=${3:?timing prompts}
name=$(jq -er .model "$deployment/package/muxrt_model.json")
report=$(jq -ce --arg name "$name" '
    .samples[8].prompt as $p | select(($p|length)==512) |
    (17,18,19,33,34,35,64,128,129,240,254,255,256,257,258,259,272,288,304,384,496,511,512,513,640) as $n |
    (512,256,127,65,32,17,16) as $cap |
    {id:"\($n)-\($cap)",model:$name,task:"generate",
     input:{input_ids:($p+$p)[:$n],prefill_chunk:$cap,max_new_tokens:8,
            return_logprobs:true,temperature:0,top_k:1}}
' "$panel" | "$host" stream "$deployment/deploy.json" --reuse |
jq -ecs '
    if length!=175 or any(.[]; (.ok.token_ids|length)!=8 or
         (.ok.token_logprobs|length)!=8 or any(.ok.token_logprobs[];type!="number" or (isfinite|not) or .>0))
    then error("incomplete generation") else . end |
    [range(length) as $i | .[($i/7|floor)*7].ok as $ref |
     {request:$i,changed:(.[$i].ok.token_ids!=$ref.token_ids),scores:(.[$i].ok.token_logprobs!=$ref.token_logprobs)}] |
    {requests:length,changed:map(select(.changed)|.request),scores:map(select(.scores)|.request)}
')
printf "%s\n" "$report"
jq -e '.changed==[] and .scores==[]' <<<"$report" >/dev/null
