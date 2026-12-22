#!/usr/bin/env bash
# Compare repeated exact shapes with fresh workers on two slots. Prompts
# change on each pass. Alternate the scoring contract without changing IDs.
set -euo pipefail
host=$(realpath -e "${1:?host}")
checkpoint=${2:?checkpoint}
prompts=${3:?prompt panel}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
"$host" import "$checkpoint" "$work/model" --max-sessions 2 --context-tokens 1024 >&2
model=$(jq -er .model "$work/model/package/muxrt_model.json")
deploy=$work/model/deploy.json
jq -c --arg model "$model" '
    [.samples[].prompt|select(length>=128)|.[:117]] as $prefixes |
    if ($prefixes[:16]|unique|length)!=16 then error("expected distinct input windows") else . end |
    range(8) as $i | [range(2) as $slot |
      {model:$model,id:($i*2+$slot|tostring),task:"generate",trace:true,
       input:{input_ids:$prefixes[$i*2+$slot],max_new_tokens:4,
              temperature:0,top_k:1,return_logprobs:($i%2==1)}}]
' "$prompts" >"$work/requests"
while read -r pair; do
    "$host" run "$deploy" <<<"$pair"
done <"$work/requests" >"$work/base"
"$host" run "$deploy" <"$work/requests" >"$work/reused"
jq -es --slurpfile base "$work/base" '
    def outputs: sort_by(.id)|map([.id,.ok]);
    length==16 and (map(.id)|unique|length)==16 and
    all(.[]; (.ok.token_ids|length)==4 and
        (if ((.id|tonumber) % 4)>=2 then (.ok.token_logprobs|length)==4 else (.ok|has("token_logprobs")|not) end) and
        any(.trace[]; .batch_width==2)) and
    outputs==($base|outputs)
' "$work/reused"
