#!/usr/bin/env bash
# Diagnostic only. Force the peer history so a wrong greedy choice cannot
# change later inputs. Compare normal streaming only up to first divergence.
set -euo pipefail
host=${1:?host}
checkpoint=${2:?checkpoint}
panel=${3:?prompts}
pair=${4:?paired timing capture}
trace=${5:?candidate trace}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
sha=$(sha256sum "$panel" | cut -d' ' -f1)
tokenizer=$(sha256sum "$checkpoint/tokenizer.json" | cut -d' ' -f1)
jq -en --arg sha "$sha" --arg tok "$tokenizer" --slurpfile p "$panel" --slurpfile b "$pair" --slurpfile t "$trace" '
    def valid: (.ids|length)==16 and all(.ids[];type=="number" and .>=0 and floor==.)
        and (.token_logprobs|length)==16 and all(.token_logprobs[];type=="number" and isfinite and .<=0);
    ($p[0].samples|length) as $n |
    $p[0].local_source_sha256["tokenizer.json"]==$tok and
    $n>0 and $b[0].greedy_verified==true and $b[0].mode=="timing" and $b[0].peer!="self" and
    all([$b[0],$t[0]][]; .panel_sha256==$sha and (.samples|length)==$n and
        all(.samples|to_entries[]; .key as $i | .value.case==$i and
            .value.length==($p[0].samples[$i].prompt|length))) and
    all($b[0].samples[].peer;valid) and all($t[0].samples[].local;valid)
' >/dev/null
"$host" import "$checkpoint" "$work/model" --context-tokens 1024 >/dev/null
name=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -c --arg name "$name" --slurpfile b "$pair" '
    .samples|to_entries[]|.key as $i|range(16) as $j|
    {id:"\($i)-\($j)",model:$name,task:"generate",trace:true,input:{
      input_ids:(.value.prompt+$b[0].samples[$i].peer.ids[:$j]),
      return_logprobs:true,max_new_tokens:1,temperature:0,top_k:1}}
' "$panel" | "$host" stream "$work/model/deploy.json" --reuse >"$work/rows"
jq -es --slurpfile b "$pair" --slurpfile t "$trace" '
    if length!=($b[0].samples|length)*16 then error("incomplete replay") else . end |
    to_entries | map((.key/16|floor) as $i | (.key%16) as $j |
        .value as $r | $b[0].samples[$i].peer as $peer | $t[0].samples[$i].local as $local |
        if $r.trace[-1].resources.cached_tokens!=($b[0].samples[$i].length+$j) or ($r.ok.token_ids[0]|type!="number" or .<0 or floor!=.) or ($r.ok.token_ids|length)!=1 or
           ($r.ok.token_logprobs|length)!=1 or
           ($r.ok.token_logprobs[0]|type!="number" or (isfinite|not) or .>0)
        then error("invalid replay row \($i)-\($j) \($r)") else . end |
        if $j==0 and ($r.ok.token_ids[0]!=$local.ids[0] or $r.ok.token_logprobs[0]!=$local.token_logprobs[0])
        then error("first prediction differs from supplied trace") else . end |
        {case:$i,step:$j,token:$r.ok.token_ids[0],logprob:$r.ok.token_logprobs[0],
         match:($r.ok.token_ids[0]==$peer.ids[$j]),
         shared:($peer.ids[:$j]==$local.ids[:$j]),
         incremental_match:($local.ids[$j]==$peer.ids[$j])}) |

    {panel_sha256:$b[0].panel_sha256,positions:length,
     matches:(map(select(.match))|length),
     shared_decode:([.[]|select(.shared and .step>0)]|group_by([.incremental_match,.match])|
        map({incremental:.[0].incremental_match,recomputed:.[0].match,count:length})),
     predictions:map([.token,.logprob])}
' "$work/rows"
