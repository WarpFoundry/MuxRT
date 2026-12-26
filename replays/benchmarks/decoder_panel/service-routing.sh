#!/usr/bin/env bash
# Compare two resident BF16 layouts from one native checkpoint.
set -euo pipefail
[[ $# == 2 ]] || { echo "expected HOST CHECKPOINT" >&2; exit 2; }
host=$(realpath -e "$1")
panel=$(dirname "$(realpath -e "$0")")/../../evidence/graph-checkpoint/hyperflare-baseline/samples.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference MUXRT_CACHE=$work/cache MUXRT_TIMING_CACHE=0
"$host" import "$2" "$work/test" --context-tokens 1024 --max-sessions 1 >&2
cd "$work/test"
file=package/muxrt_model.json
cp "$file" orig
jq -e '(.targets.cuda.worker_options.muxrt_resident_layouts | length)>0' orig >/dev/null
jq '.targets.cuda.service_timing_budget.generate="/max_new_tokens" | .targets.cuda |= [(.|.profile="base"|del(.worker_options.muxrt_resident_layouts)),(.|.profile="wide")]' orig > "$file"
jq '.models |= [.[0]+{profile:"base"},.[0]+{profile:"wide"}]' deploy.json >both.json
name=$(jq -r .model orig)
jq -c --arg name "$name" '.samples[2]|{id:"t",model:$name,task:"generate",trace:true,input:{input_ids:.prompt,max_new_tokens:12,temperature:0,top_k:1}}' "$panel" >req
"$host" run both.json <req >probe
base=$(jq -er '.plan|select(test("@profile=(wide|base)$"))|sub("wide$";"base")' probe)
wide=${base%base}wide
jq -c --arg base "$base" --arg wide "$wide" --arg name "$name" '
    .samples[:3] | to_entries[] | .key as $j | .value.prompt as $p |
    range(16) as $i | {id:(($j*16+$i)|tostring),model:$name,task:"generate",trace:true,
    input:{input_ids:$p,max_new_tokens:12,temperature:0,top_k:1}} |
    if $i<12 then .plan=([$base,$wide][$i%2]) else . end' "$panel" > stream
coproc RUNNER { "$host" run both.json; }
pid=$RUNNER_PID
send=${RUNNER[1]}
while read -r line; do
    printf '%s\n' "$line" >&"$send"
    read -r -t 90 reply <&"${RUNNER[0]}"
    printf '%s\n' "$reply"
done <stream >answers
exec {send}>&-
wait "$pid"
jq -cse --arg name "$name" '
    def layout: .plan|split("@profile=")|last;
    def median: .[-5:]|sort|.[2];
    def bylayout($rows): ["base","wide"]|map(. as $key |
        [$rows[]|select(layout==$key)]|{plan:$key,open_ms:(map(.trace[0].ms)|median),work_ms:(map(.work_ms)|median)});
    if length!=48 or any(to_entries[]; .value.id!=(.key|tostring) or
        (.value.ok.token_ids|length)!=12 or (.value.trace|length)!=12 or
        (.key%16<12 and (.value|layout)!=["base","wide"][.key%2]))
    then error("missing or incorrect response") else . end |
    . as $all | range(3) as $j |
    $all[$j*16:($j+1)*16] as $rows |
    if ($rows|map(.ok.token_ids)|unique|length)!=1 then error("token mismatch") else . end |
    {model:$name,input_tokens:([16,128,512][$j]),
     samples:($rows[2:12]|map({plan:layout,open_ms:.trace[0].ms,work_ms:.work_ms})),
     profiles:bylayout($rows[2:12]),
     auto:[range(12;16) as $n | {expected:(bylayout($rows[2:$n])|min_by(.work_ms).plan),
        chosen:($rows[$n]|layout),work_ms:$rows[$n].work_ms}]}
    | if any(.auto[];.expected!=.chosen) then error("routing mismatch \(.)") else . end' answers
