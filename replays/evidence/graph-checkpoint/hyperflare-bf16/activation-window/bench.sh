#!/usr/bin/env bash
set -euo pipefail
host=$(realpath -e "$1")
model=$(realpath -e "$2")
panel=$(realpath -e "$3")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache MUXRT_LOCAL_STORAGE=reference
"$host" import "$model" "$work/deploy" --context-tokens 1024 --max-sessions 1 >&2
name=$(jq -er .model "$work/deploy/package/muxrt_model.json")
jq -ce --arg name "$name" '
    [.samples[]|select((.prompt|length)==512)] as $p |
    (16,128,512) as $n | range(4) as $round | range(10) as $i | range(4) as $j |
    {id:([$n,$round,$i,$j]|join("-")),model:$name,task:"generate",trace:true,
     input:{input_ids:$p[$i].prompt[:$n],max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}}' "$panel" >"$work/in"
MUXRT_MEASURE_WORKER_STEPS=1 "$host" stream "$work/deploy/deploy.json" --reuse <"$work/in" |
jq -ces --slurpfile request "$work/in" '
    if length!=480 or any(.[];(.ok.token_ids|length)!=1 or (.ok.token_logprobs|length)!=1)
    then error("incomplete stream") else
      to_entries|map({id:$request[.key].id,token:.value.ok.token_ids[0],
          score:.value.ok.token_logprobs[0],ns:([.value.trace[] | select(.phase=="prefill") |
            .resources.generation_timing.steps[0].device_stream_ns]|add)})
    end' | gzip -n
