#!/usr/bin/env bash
# Exercise a local checkpoint through the installed host, including two live slots.
set -euo pipefail
host=${1:?host}
source_dir=${2:?checkpoint}
panel=${3:?reference samples.json}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
"$host" import "$source_dir" "$work/model" --max-sessions 2 --context-tokens 1024
name=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -c --arg name "$name" '
    .samples | [.[6],.[7],.[8]] | to_entries[] |
    {model:$name,id:(.key|tostring),task:"generate",trace:true,
     input:{input_ids:.value.prompt,max_new_tokens:16}}
' "$panel" >"$work/serial"
deploy="$work/model/deploy.json"
"$host" stream "$deploy" --reuse <"$work/serial" >"$work/base"
jq -sc '[.[0],.[1]], [.[2],.[0]]' "$work/serial" |
    jq -c 'to_entries|map(.value.id += ("-"+(.key|tostring))|.value)' |
    "$host" run "$deploy" >"$work/pairs"
jq -es --slurpfile base "$work/base" '
    length==4 and ($base|length)==3 and
    (map(.id)|sort)==["0-0","0-1","1-1","2-0"] and
    any(.[].trace[]; .batch_width==2) and
    all(.[]; (.ok.token_ids|length)==16 and
        .ok.token_ids==$base[.id|split("-")[0]|tonumber].ok.token_ids)
' "$work/pairs"
# Recompute the same prompts across different history boundaries.
jq -c '.input.prefill_chunk=17' "$work/serial" |
    "$host" stream "$deploy" --reuse >"$work/chunks"
jq -es --slurpfile base "$work/base" '
    length==3 and all(to_entries[]; (.value.ok.token_ids|length)==16 and
      .value.ok.token_ids==$base[.key].ok.token_ids)
' "$work/chunks"
# Compare each incremental prediction with a fresh session on the full prefix.
jq -c --slurpfile base "$work/base" '
    . as $r | ($r.id|tonumber) as $i | range(16) as $step |
    .id=($r.id+"-"+($step|tostring)) |
    .input.input_ids += $base[$i].ok.token_ids[:$step] |
    .input.max_new_tokens=1 | .trace=false
' "$work/serial" | "$host" stream "$deploy" --reuse >"$work/recompute"
jq -es --slurpfile base "$work/base" '
    length==48 and all(to_entries[]; .key as $i |
        .value.ok.token_ids==[$base[($i/16|floor)].ok.token_ids[$i%16]])
' "$work/recompute"
# The first token writes K/V directly to the session. Decode stages Q/K/V
# together. Compare both layouts below the 16-row GEMM threshold.
jq -c 'select(.id=="0") | .input.input_ids |= .[:1] | .input.max_new_tokens=8' \
    "$work/serial" >"$work/single"
"$host" stream "$deploy" --reuse <"$work/single" >"$work/decoded"
jq -c --slurpfile generated "$work/decoded" '
    range(8) as $step | .id=($step|tostring) |
    .input.input_ids += $generated[0].ok.token_ids[:$step] |
    .input.max_new_tokens=1
' "$work/single" | "$host" stream "$deploy" --reuse >"$work/short"
jq -es --slurpfile generated "$work/decoded" '
    length==8 and ($generated|length)==1 and
    all(.[]; (.ok.token_ids|length)==1) and
    [.[].ok.token_ids[0]]==$generated[0].ok.token_ids
' "$work/short"
