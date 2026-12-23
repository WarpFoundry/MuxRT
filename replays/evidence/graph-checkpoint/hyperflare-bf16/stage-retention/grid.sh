#!/usr/bin/env bash
set -euo pipefail
host=$(realpath -e "$1")
models=$(realpath -e "$2")
questions=$(realpath -e "$3")
base=$(realpath -e "$4")
mkdir "$5"
out=$(realpath "$5")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache
for n in 2 4; do
    model="Qwen3.5-${n}B"
    src=$models/$model
    (cd "$src"; sha256sum --quiet -c "$base/direct-2b-4b/checkpoint$n.sha256")
    "$host" import "$src" "$work/deploy" --context-tokens 1024 --max-sessions 1 >&2
    gzip -dc "$base/block-policies/scalar$n.json.gz" >"$work/control"
    jq -ecs --arg model "$model" --arg sha "$(sha256sum <"$questions"|cut -d' ' -f1)" '
      .[0] as $q|.[1:] as $runs|
      if ($q.rows|length)!=384 or any($runs[]; .quality_sha!=$sha or
         [.rows[]|[.id,.answer]]!=[$q.rows[]|[.id,$q.letters[.answer]]])
      then error("mismatched questions") else
      range(384) as $i|select(any($runs[];.rows[$i]|.token==.answer or .reverse==.answer))|
      $q.rows[$i]|{id:(.id|tostring),model:$model,task:"generate",
        input:{input_ids:.tokens,max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}}
      end' "$questions" "$work/control" "$base/direct-2b-4b/peer$n.json" "$base/rebuilt-cores/$n/peer$n.json" >"$work/in"
    for delta in scalar matrix ffn mixer;do
        for gqa in scalar matrix ffn mixer;do
            # The other six combinations have already been tested.
            [[ $delta != "$gqa" && $delta-$gqa != matrix-scalar && $delta-$gqa != scalar-matrix ]] || continue
            AUDIT_DELTA=$delta AUDIT_GQA=$gqa "$host" stream "$work/deploy/deploy.json" --reuse <"$work/in" >"$work/raw"
            jq -ecs --slurpfile inputs "$work/in" '
              if length!=($inputs|length) or any(.[];(.ok.token_ids|length)!=1 or (.ok.token_logprobs|length)!=1)
              then error("incomplete trace") else
              [to_entries[]|{id:($inputs[.key].id|tonumber),token:.value.ok.token_ids[0],score:.value.ok.token_logprobs[0]}] end' "$work/raw" >"$out/$n-$delta-$gqa.json"
            echo "$n $delta $gqa"
        done
    done
    find "$work/deploy" "$work/cache" -depth -delete
done
