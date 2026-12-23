#!/usr/bin/env bash
set -euo pipefail
host=$(realpath "$1")
models=$(realpath "$2")
panels=$(realpath "$3")
base=$(realpath "$4")
mkdir "$5"
out=$(realpath "$5")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache
for n in 4 2;do
    unset ALL_MATRIX SHORT_MATRIX
    if [[ $n == 2 ]]; then export ALL_MATRIX=1;fi
    name=Qwen3.5-${n}B
    (cd "$models/$name";sha256sum -c --quiet "$base/direct-2b-4b/checkpoint$n.sha256")
    "$host" import "$models/$name" "$work/deploy" --context-tokens 1024 --max-sessions 1 >&2
    for set in questions holdout;do
        gzip -dc "$base/fresh-panels-5ea78f6a/$n/$set/pt2.json.gz" >"$work/control"
        jq -ces --arg sha "$(sha256sum <"$panels/$set.json"|cut -d' ' -f1)" --arg name "$name" '
            . as [$p,$c] | if $sha!=$c.quality_sha or ($p.rows|length)!=384 or
            [$p.rows[]|[.id,$p.letters[.answer]]]!=[$c.rows[]|[.id,.answer]]
            then error("wrong panel") else $p.rows[] |
            {id:(.id|tostring),model:$name,task:"generate",input:{input_ids:.tokens,max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}} end
        ' "$panels/$set.json" "$work/control" >"$work/in"
        for policy in default short;do
            unset SHORT_MATRIX
            if [[ $policy == short ]];then export SHORT_MATRIX=1;fi
            "$host" stream "$work/deploy/deploy.json" --reuse <"$work/in" >"$work/raw"
            jq -ces --slurpfile inputs "$work/in" '
                if length!=384 or any(to_entries[];
                   (.value.ok.token_ids|length)!=1 or (.value.ok.token_logprobs|length)!=1)
                then error("incomplete output") else
                [ to_entries[] | {id:($inputs[.key].id|tonumber),token:.value.ok.token_ids[0],score:.value.ok.token_logprobs[0]} ] end
            ' "$work/raw" >"$out/$n-$set-$policy.json"
            printf "%s %s %s " "$n" "$set" "$policy"
            jq -cs '.[0].rows as $x| .[1] as $y|[range(384)as $i | [$x[$i],$y[$i]]] |
                {correct:map(select(.[0].answer==.[1].token))|length,changed:map(select(.[0].score!=.[1].score))|length,
                 lost:map(select(.[0].answer==.[0].token and .[0].token!=.[1].token)|.[0].id),
                 gained:map(select(.[0].answer!=.[0].token and .[0].answer==.[1].token)|.[0].id)}' "$work/control" "$out/$n-$set-$policy.json"
        done
    done
    find "$work/deploy" "$work/cache" -depth -delete
done
