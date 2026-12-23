#!/usr/bin/env bash
# Compare a live native generation resumed twice against an uninterrupted run.
set -euo pipefail
host=$(realpath -e "${1:?installed muxrt}")
deploy=$(realpath -e "${2:?imported model directory}")
scored=false
if [[ $# == 3 && $3 == --scores ]]; then
    scored=true
elif [[ $# != 2 ]]; then
    echo 'expected HOST DEPLOY_DIR [--scores]' >&2
    exit 2
fi
model=$(jq -er .model "$deploy/package/muxrt_model.json")
jq -nc --arg name "$model" --argjson scored "$scored" '
    16,128,512,513,1009 | . as $n |
    {model:$name,id:($n|tostring),task:"generate",
     input:{input_ids:[range(0;$n)|(.%97)+16],max_new_tokens:16,
            return_logprobs:$scored,temperature:0,top_k:1}} |
    ., (.id+="-split"|.input.max_new_tokens=1|.input.more_generation=true),
    {sequence:0,end:false,data:{max_new_tokens:7}},
    {sequence:1,end:true,data:{max_new_tokens:8}}
' | "$host" stream "$deploy/deploy.json" --reuse |
    jq -es --arg model "$model" --argjson scored "$scored" \
      --arg worker "$(sha256sum <"$deploy/package/worker" | cut -d' ' -f1)" \
      -f "$(dirname "$0")/resume.jq"
