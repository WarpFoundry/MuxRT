#!/usr/bin/env bash
# Capture greedy token scores for offline graph comparison, without timings.
set -euo pipefail
host=${1:?host}
checkpoint=${2:?checkpoint}
panel=${3:?prompt panel}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
sha=$(sha256sum "$checkpoint/tokenizer.json" | cut -d' ' -f1)
jq -e --arg sha "$sha" '.local_source_sha256["tokenizer.json"]==$sha and
  (.samples|length)>0 and all(.samples[]; .prompt|type=="array" and length>0)' "$panel" >/dev/null
"$host" import "$checkpoint" "$work/model" >/dev/null
name=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -c --arg name "$name" '.samples|to_entries[]|
  {id:(.key|tostring),model:$name,task:"generate",input:{input_ids:.value.prompt,
   return_logprobs:true,max_new_tokens:16,temperature:0,top_k:1}}' "$panel" |
  "$host" stream "$work/model/deploy.json" --reuse >"$work/answers"
jq -e -c -s --slurpfile panel "$panel" --arg sha "$(sha256sum "$panel"|cut -d' ' -f1)" '
  if length!=($panel[0].samples|length) or any(.[];
    (.ok.token_ids|length)!=16 or (.ok.token_logprobs|length)!=16)
  then error("incomplete greedy trace") else . end |
  {panel_sha256:$sha,mode:"trace",samples:(to_entries|map(.key as $i |
    {case:$i,length:($panel[0].samples[$i].prompt|length),
     local:{ids:.value.ok.token_ids,token_logprobs:.value.ok.token_logprobs}}))}
' "$work/answers"
