#!/usr/bin/env bash
# Differential state check against a full-row worker. The alternate order
# is a synthetic execution fixture and must not be used to score quality.
set -euo pipefail
base=$(realpath -e "${1:?baseline host}")
candidate=$(realpath -e "${2:?candidate host}")
source_dir=$(realpath -e "${3:?block checkpoint}")
panel=$(realpath -e "${4:?panel}")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
for kind in gqa delta; do
    src="$work/$kind"
    mkdir "$src"
    ln -s "$source_dir"/{model.safetensors,tokenizer.json} "$src/"
    jq -e --arg kind "$kind" '
        (.blocks | map(.kind) | rindex($kind)) as $i |
        if $i==null then error("missing block kind")
        else .blocks |= (.[:$i]+.[$i+1:]+[.[$i]]) end
    ' "$source_dir/config.json" >"$src/config.json"
    for side in base candidate; do
        host=${!side}
        target="$work/$kind-$side"
        "$host" import "$src" "$target" --context-tokens 1024 >&2
        name=$(jq -er .model "$target/package/muxrt_model.json")
        jq -c --arg name "$name" '
            .samples[8].prompt as $p |
            (1,15,16,17,31,32,33,47,48,49,127,128,129,255,256,257,272,384,511,512) as $n |
            (17,512) as $chunk |
            {id:"\($n)-\($chunk)",model:$name,task:"generate",
             input:{input_ids:$p[:$n],prefill_chunk:$chunk,max_new_tokens:8,return_logprobs:true,temperature:0,top_k:1}}
        ' "$panel" | "$host" stream "$target/deploy.json" --reuse |
            jq -es 'if length==40 and all(.[];(.ok.token_ids|length)==8 and
                    (.ok.token_logprobs|length)==8 and all(.ok.token_logprobs[];type=="number" and isfinite and .<=0))
                    then map([.ok.token_ids,.ok.token_logprobs]) else error("incomplete replay") end' >"$target/ids"
    done
    cmp "$work/$kind-base/ids" "$work/$kind-candidate/ids"
    echo "$kind 40 prompts, 320 IDs and scores matched"
done

# The original graph also exercises arbitrary row lengths. This additional
# comparison needs no answer key and cannot select a plan by question ID.
if [[ $# == 5 ]]; then
    for side in base candidate; do
        host=${!side}
        target="$work/original-$side"
        "$host" import "$source_dir" "$target" --context-tokens 1024 >&2
        name=$(jq -er .model "$target/package/muxrt_model.json")
        jq -ce --arg name "$name" --arg sha "$(sha256sum "$source_dir/tokenizer.json" | cut -d' ' -f1)" '
            if .tokenizer!=$sha or (.rows|length)!=384 then error("invalid panel") else . end |
            (.rows[], (.rows|reverse[])) |
            {id:(.id|tostring),model:$name,task:"generate",
             input:{input_ids:.tokens,max_new_tokens:1,return_logprobs:true,temperature:0,top_k:1}}
        ' "$5" | "$host" stream "$target/deploy.json" --reuse |
            jq -es 'map(.ok|[.token_ids,.token_logprobs]) |
                    if length==768 and .[:384]==(.[384:]|reverse) and
                       all(.[]; (.[0]|length)==1 and (.[0][0]|type=="number" and .>=0 and .==floor) and
                                (.[1]|length)==1 and (.[1][0]|type=="number" and isfinite and .<=0))
                    then .[:384][] else error("incomplete or unstable replay") end' >"$target/scored"
    done
    cmp "$work/original-base/scored" "$work/original-candidate/scored"
    echo "original 384 prompts, IDs and scores matched in both orders"
fi
