#!/usr/bin/env bash
# Compare a shared catalog with two isolated checkpoint imports on one GPU.
set -euo pipefail
host=$(realpath -e "${1:?muxrt executable}")
dual=$(mktemp -d)
trap 'find "$dual" -depth -delete' EXIT
"$host" import "${2:?first checkpoint}" "$dual/h" --context-tokens 1024
"$host" import "${3:?second checkpoint}" "$dual/q" --context-tokens 1024
bin=$(dirname "$host")
jq -n '{models:["h","q"]|map({device:"gpu",path:(.+"/package"),prewarm:true})}' >"$dual/deploy.json"
for role in h q; do
    name=$(jq -er .model "$dual/$role/package/muxrt_model.json")
    jq -nc --arg name "$name" --arg role "$role" '
        {model:$name,id:$role,task:"generate",input:{input_ids:[range(16;32)],max_new_tokens:16}}
    ' >"$dual/$role.input"
    PATH="$bin" "$host" run "$dual/$role/deploy.json" <"$dual/$role.input" >"$dual/$role.output"
done
# One invalid request must not spoil the other model or subsequent valid requests.
jq -sc '
    ., [ (.[0]|.id="other"), (.[1]|.id="invalid"|.input.input_ids=[2147483647]) ],
    (reverse | map(.id+="-repeat"))
' "$dual/h.input" "$dual/q.input" | PATH="$bin" "$host" run "$dual/deploy.json" >"$dual/both"
jq -es --slurpfile refs <(cat "$dual/h.output" "$dual/q.output") '
    ($refs|map({key:.id,value:.ok.token_ids})|from_entries) as $want |
    (map(.id)|sort)==["h","h-repeat","invalid","other","q","q-repeat"] and
    all(.[];
        if .id=="invalid" then .error_kind=="invalid_request"
        else (if .id=="other" then "h" else .id|split("-")[0] end) as $key |
             (.ok.token_ids|length)==16 and .ok.token_ids==$want[$key]
        end)
' "$dual/both"
