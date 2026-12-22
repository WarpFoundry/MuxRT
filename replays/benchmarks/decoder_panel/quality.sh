#!/usr/bin/env bash
# Score first-token choices against a frozen panel in both request orders.
set -euo pipefail
host=${1:?host}
checkpoint=${2:?checkpoint}
panel=${3:?quality panel}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
sha=$(sha256sum "$checkpoint/tokenizer.json" | cut -d' ' -f1)
jq -e --arg sha "$sha" '.tokenizer==$sha and (.rows|length)>0' "$panel" >/dev/null
"$host" import "$checkpoint" "$work/model" >/dev/null
name=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -c --arg name "$name" '
    (.rows[],(.rows|reverse[])) |
    {id:(.id|tostring),model:$name,task:"generate",input:{input_ids:.tokens,max_new_tokens:1}}
' "$panel" | "$host" stream "$work/model/deploy.json" --reuse >"$work/answers"
jq -e -c -s --slurpfile data "$panel" --arg sha "$(sha256sum "$panel" | cut -d' ' -f1)" '
    $data[0] as $p | ($p.rows|length) as $n |
    if length!=2*$n or any(.[]; (.ok.token_ids|length)!=1)
    then error("missing answer") else . end |
    map(.ok.token_ids[0]) |
    if .[:$n] != (.[$n:]|reverse) then error("unstable answers") else .[:$n] end |
    to_entries | map(.key as $i | .value as $token | $p.rows[$i] as $q |
      ($p.letters|to_entries|map(select(.value==$token))|.[0].key) as $letter |
      {id:$q.id,token:$token,correct:($letter==$q.answer),
       invalid:($letter==null or (($letter|explode|.[0])-65 >= $q.choices))}) |
    {panel_sha256:$sha,source_sha256:$p.source_sha256,tokenizer:$p.tokenizer,
     orders:["forward","reverse"],total:length,correct:(map(select(.correct))|length),
     invalid:(map(select(.invalid))|length),answers:.}
' "$work/answers"
