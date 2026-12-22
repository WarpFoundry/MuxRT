#!/usr/bin/env bash
# Bind one package to two different session ceilings without reimporting.
set -euo pipefail
host=$(realpath -e "${1:?muxrt}")
checkpoint=${2:?checkpoint}
panel=$(realpath -e "${3:?timing panel}")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
"$host" import "$checkpoint" "$work/model" --context-tokens 1024 --max-sessions 2 >&2
cd "$work/model"
model=$(jq -er .model package/muxrt_model.json)
jq -ce --arg model "$model" '
    .samples[8].prompt | select(length==512) |
    {id:"check",model:$model,task:"generate",trace:true,
     input:{input_ids:.,max_new_tokens:4,temperature:0,top_k:1,return_logprobs:true}}' "$panel" >request
jq -e '.targets.cuda | .max_sessions==2 and
    (.session_mib["$device"]==([.state_spec.groups[] |
        .layers*(.bytes_per_seq+.bytes_per_token*(.page_tokens//0))] | add/1048576|ceil))' \
    package/muxrt_model.json >/dev/null
for slots in 1 2; do
    jq --argjson n "$slots" '.models[0].max_sessions=$n' deploy.json >bound.json
    "$host" resolve bound.json | jq -e --argjson n "$slots" '
        .plans[0] | .max_sessions==$n and .fixed_memory!=null and
        (.session_mib[.compute[0]]>0)' >/dev/null
    "$host" stream bound.json --reuse <request >"$slots.json"
done
jq -es '
    if length!=2 or .[0].ok!=.[1].ok or (.[0].ok.token_ids|length)!=4 or
       (.[0].ok.token_logprobs|length)!=4 or
       (map(.trace[0].resources.next_batch_work.limit)!=[512,1024])
    then error("incorrect bound capacity or changed generation")
    else {work_limits:map(.trace[0].resources.next_batch_work.limit),result:.[0].ok} end' 1.json 2.json
