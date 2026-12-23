#!/usr/bin/env bash
# Compare two live sessions against serial greedy execution near the context cap.
set -euo pipefail
host=$(realpath -e "$1")
source=$(realpath -e "$2")
panel=$(realpath -e "$3")
cap=${4:-1024}
[[ "$cap" =~ ^(1024|2048|4096)$ ]]
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
"$host" import "$source" "$work/model" --context-tokens "$cap" --max-sessions 2 >&2
model=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -ce --arg model "$model" --argjson cap "$cap" '
  [.samples[].prompt|select(length==512)] as $p |
  [($cap-16),($cap-17),513,127]|to_entries[] |
  .key as $i | .value as $n |
  {model:$model,id:($i|tostring),task:"generate",
   input:{input_ids:([range($n) as $t | 1024+($p[($i+($t/512|floor))%($p|length)][$t%512]%45000)]),
          max_new_tokens:8,temperature:0,top_k:1}}' "$panel" >"$work/inputs"
"$host" stream "$work/model/deploy.json" --reuse <"$work/inputs" >"$work/serial"
jq -sc 'map(.trace=true) | (.,(reverse|map(.id=((.id|tonumber)+4|tostring)))) | .[:2],.[2:]' "$work/inputs" |
    "$host" run "$work/model/deploy.json" >"$work/pairs"
jq -es --argjson cap "$cap" --slurpfile base "$work/serial" --slurpfile input "$work/inputs" '
  if ($base|length)!=4 or length!=8 or (map(.id|tonumber)|sort)!=[range(8)] or
     any(($base[],.[]); (.ok.token_ids|length)!=8)
  then error("incomplete generation") else . end |
  {capacity:$cap,requests:length,lengths:[$input[].input.input_ids|length],serial:[$base[].ok.token_ids],
   paired:map({id,ids:.ok.token_ids,width:([.trace[].batch_width]|max)}),
   changed:map(select(.ok.token_ids!=$base[(.id|tonumber)%4].ok.token_ids)|.id)}
' "$work/pairs" >"$work/report"
cat "$work/report"
jq -e '.changed==[] and all(.paired[];.width==2)' "$work/report" >/dev/null
