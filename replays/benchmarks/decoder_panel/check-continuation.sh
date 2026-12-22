#!/usr/bin/env bash
# Compare a real incremental decode step to replay with the same model's
# first generated token appended. Keep the label panel out of plan selection.
set -euo pipefail
host=${1:?host}
deploy=${2:?deployment}
panel=${3:?questions}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
name=$(jq -er .model "$deploy/package/muxrt_model.json")
tok=$(sha256sum <"${4:?tokenizer.json}" | cut -d' ' -f1)
jq -ce --arg name "$name" --arg tok "$tok" '
    if .tokenizer!=$tok or (.rows|length)==0 or (.rows|length)!=(.rows|unique_by(.id)|length)
    then error("wrong or empty question panel") else .rows[] end |
    {id:(.id|tostring),model:$name,task:"generate",input:{input_ids:.tokens,
      max_new_tokens:2,temperature:0,top_k:1,return_logprobs:true}}
' "$panel" >"$work/requests"
generate() {
    "$host" stream "$deploy/deploy.json" --reuse | jq -ce --argjson n "$1" '
        .ok | if (.token_ids|type=="array" and length==$n and all(.[];type=="number" and isfinite and floor==. and .>=0)) and
            (.token_logprobs|type=="array" and length==$n and all(.[];type=="number" and isfinite and .<=0))
        then . else error("incomplete scored response") end'
}
generate 2 <"$work/requests" >"$work/live"
jq -ces --slurpfile requests "$work/requests" '
    if length!=($requests|length) then error("missing incremental reply") else to_entries[] end |
    .value.token_ids[0] as $first | $requests[.key] | .input.input_ids+=[$first] | .input.max_new_tokens=1
' "$work/live" | generate 1 >"$work/full"
jq -es --arg hash "$(sha256sum <"$panel" | cut -d' ' -f1)" --slurpfile live "$work/live" --slurpfile requests "$work/requests" '
    if length!=($live|length) then error("missing recomputation") else to_entries end |
    map(.key as $i | $live[$i] as $x | .value as $y |
        {id:$requests[$i].id, length:($requests[$i].input.input_ids|length),
         first:[$x.token_ids[0],$x.token_logprobs[0]], decode:[$x.token_ids[1],$x.token_logprobs[1]],
         replay:[$y.token_ids[0],$y.token_logprobs[0]]}) |
    {panel_sha256:$hash, requests:length, changed:map(select(.decode[0]!=.replay[0]))|length,
     scores_changed:map(select(.decode[1]!=.replay[1]))|length, samples:.}
' "$work/full"
