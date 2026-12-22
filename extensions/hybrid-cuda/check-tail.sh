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
            (1,15,16,17,31,32,33,47,48,49,127,128,129,511,512) as $n |
            (17,512) as $chunk |
            {id:"\($n)-\($chunk)",model:$name,task:"generate",
             input:{input_ids:$p[:$n],prefill_chunk:$chunk,max_new_tokens:8}}
        ' "$panel" | "$host" stream "$target/deploy.json" --reuse |
            jq -es 'if length==30 and all(.[];(.ok.token_ids|length)==8)
                    then map(.ok.token_ids) else error("incomplete replay") end' >"$target/ids"
    done
    cmp "$work/$kind-base/ids" "$work/$kind-candidate/ids"
    echo "$kind 30 prompts, 240 IDs matched"
done
