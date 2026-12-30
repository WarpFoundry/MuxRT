#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || exit 2
host=$1 dep=$2 panel=$3
[[ $(sha256sum <"$panel"|cut -d' ' -f1) == 1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ]]
name=$(jq -er .model "$dep/package/muxrt_model.json")
coproc ENGINE { MUXRT_LOCAL_STORAGE=reference "$host" run "$dep/deploy.json"; }
pid=$ENGINE_PID writer=${ENGINE[1]} reader=${ENGINE[0]}
count=0
for mode in prefix short;do
    while IFS= read -r item;do
        [[ $(jq -r ".[1]" <<<"$item") == 0 ]] || continue
        jq -c --arg name "$name" --arg id "$count" '
            {id:$id,task:"generate",model:$name,input:{input_ids:.[3],max_new_tokens:1,
                temperature:0,top_k:1,return_logprobs:true,top_logprobs:5}}' <<<"$item" >&"$writer"
        IFS= read -r -t 360 reply <&"$reader"
        jq -ec --arg id "$count" --argjson item "$item" '
            select(.id==$id and .error==null) | .ok |
            select((.token_ids|length)==1 and (.top_logprobs|length)==1 and (.token_logprobs|length)==1) |
            {kind:$item[0],repeat:$item[1],n:$item[2],pred:("token_id:"+(.token_ids[0]|tostring)),
             score:.token_logprobs[0],
             top:(.top_logprobs[0]|map({key:("token_id:"+(.token_id|tostring)),value:.logprob})|from_entries)}' <<<"$reply"
        count=$((count+1))
    done < <(jq -c --arg mode "$mode" -f "$(dirname "$0")/../reference-lengths/inputs.jq" "$panel")
done
exec {writer}>&-
wait "$pid"
[[ $count == 23 ]]
