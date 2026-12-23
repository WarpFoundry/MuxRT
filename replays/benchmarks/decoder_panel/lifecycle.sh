#!/usr/bin/env bash
# Run against two isolated imports. No pre-existing service is contacted.
set -euo pipefail
host=$(realpath -e "${1:?path to muxrt}")
cycles=${4:-1000}
work=$(mktemp -d)
cleanup() {
    if [[ -n ${monitor:-} ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; fi
    if [[ -n ${server:-} ]]; then kill "$server" 2>/dev/null || true; wait "$server" || true; fi
    find "$work" -depth -delete
}
trap cleanup EXIT
export MUXRT_CACHE="$work/cache"
c++ -std=c++17 -Wall -Wextra -Werror "$(dirname "$0")/lifecycle.cpp" -o "$work/test"
"$host" import "${2:?first checkpoint}" "$work/a" --context-tokens 1024 --max-sessions 2 >&2
"$host" import "${3:?second checkpoint}" "$work/b" --context-tokens 1024 --max-sessions 2 >&2
first=$(jq -er .model "$work/a/package/muxrt_model.json")
second=$(jq -er .model "$work/b/package/muxrt_model.json")
reference=()
isolated=null
resume=false
if [[ $# == 5 && ( ${5:-} == --isolated || ${5:-} == --resume ) ]]; then
    for entry in a b; do
        model=$(jq -er .model "$work/$entry/package/muxrt_model.json")
        jq -cn --arg model "$model" '{id:"0",model:$model,task:"generate",
            input:{input_ids:[range(16;32)],max_new_tokens:16}}' |
            "$host" stream "$work/$entry/deploy.json" --reuse |
            jq -ecs 'if length==1 and (.[0].ok.token_ids|length)==16 then .[0].ok.token_ids
                     else error("missing isolated sequence") end' >>"$work/references"
    done
    isolated=$(jq -cs . "$work/references")
    reference=("$isolated")
    if [[ "$5" == --resume ]]; then
        resume=true
        reference+=(--resume)
    fi
elif [[ $# -gt 4 ]]; then
    echo "expected --isolated or --resume" >&2
    exit 2
fi
jq -n '{models:["a","b"]|map({device:"gpu",path:(.+"/package"),prewarm:true})}' >"$work/catalog.json"
socket=$work/s
PATH=$(dirname "$host") "$host" serve "$work/catalog.json" "$socket" >&2 &
server=$!
for ((i=0; i<600; ++i)); do
    [[ ! -S "$socket" ]] || break
    kill -0 "$server"
    sleep .1
done
test -S "$socket"
"$work/test" "$socket" "$first" "$second" 2 "${reference[@]}" >&2
workers=$(pgrep -P "$server" | paste -sd,)
sample() {
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
        awk -F, -v ids="$workers" 'index("," ids ",","," $1 ",") && $2 ~ /^ *[0-9]+$/ {print $1,$2}'
}
sample >"$work/start"
test "$(wc -l <"$work/start")" = 2
(while :; do sample; sleep 0.5; done) >"$work/samples" &
monitor=$!
"$work/test" "$socket" "$first" "$second" "$cycles" "${reference[@]}" >"$work/log"
kill -0 "$monitor"
kill "$monitor"
wait "$monitor" || true
unset monitor
sample >"$work/end"
test "$(wc -l <"$work/end")" = 2
jq -n --argjson resume "$resume" --argjson isolated "$isolated" --arg a "$first" --arg b "$second" --slurpfile progress "$work/log" --rawfile memory <(cat "$work/start" "$work/samples" "$work/end") '
    ($memory | split("\n") | map(select(length>0)|[scan("[0-9]+")|tonumber]) |
     group_by(.[0]) | map(map(.[1]) |
       {samples:length,first_mib:.[0],last_mib:.[-1],min_mib:min,max_mib:max})) as $workers |
    {progress:$progress,worker_memory:$workers} +
    (if $resume then {resume:{cancelled:[$a,$b],segments:[1,7,8]}} else {} end) +
    (if $isolated then {isolated:{models:[$a,$b],input_ids:[range(16;32)],token_ids:$isolated}} else {} end)'
