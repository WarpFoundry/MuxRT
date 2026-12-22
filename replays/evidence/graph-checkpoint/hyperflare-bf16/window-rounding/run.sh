#!/usr/bin/env bash
# Run both grants in both orders on the same deployed worker.
set -euo pipefail
host=${1:?host}
deployment=${2:?deployment directory}
panel=${3:?questions}
model=$(jq -er .model "$deployment/package/muxrt_model.json")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -ce --arg model "$model" '
  .rows[]|(512,16) as $cap|
  {model:$model,id:"\(.id)-\($cap)",task:"generate",
   input:{input_ids:.tokens,prefill_chunk:$cap,max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}}' "$panel" >"$work/requests"
"$host" stream "$deployment/deploy.json" --reuse <"$work/requests" >"$work/forward"
tac "$work/requests" | "$host" stream "$deployment/deploy.json" --reuse | tac | cmp - "$work/forward"
jq -es 'length==768 and all(.[]; (.ok.token_ids|length)==1 and
    (.ok.token_logprobs|length)==1 and (.ok.token_logprobs[0]|type=="number" and isfinite and .<=0))
' "$work/forward" >/dev/null
jq -es '. as $rows|all(range(0;768;2); $rows[.].ok==$rows[.+1].ok)' "$work/forward"
