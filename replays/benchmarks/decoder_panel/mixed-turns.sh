#!/usr/bin/env bash
# Compare phase-specific keys, shared keys and measured admission in the same native worker.
set -euo pipefail
[[ $# == 2 ]] || { echo "expected HOST CHECKPOINT" >&2; exit 2; }
host=$(realpath -e "$1")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference MUXRT_CACHE=$tmp/cache MUXRT_TIMING_CACHE=0
"$host" import "$2" "$tmp/model" --context-tokens 1024 --max-sessions 2 >&2
cd "$tmp/model"
name=$(jq -er .model package/muxrt_model.json)
run() {
    local mode=$1 pass=$2
    jq --arg mode "$mode" '.adaptive_mixed_batches=($mode=="adaptive" or $mode=="slice") |
        if $mode=="slice" then .batch_slice_ms=1 else . end' deploy.json >test.json
    jq -cn --arg model "$name" --arg mode "$mode" '
        def request($round;$n):{id:([$round,$n]|join("-")),model:$model,task:"generate",trace:true,
          input:{input_ids:[range($n)|100+.],max_new_tokens:10,temperature:0,top_k:1,
                 mix_prefill_decode:($mode!="separate"),prefill_chunk:128}};
        [request(0;768)], [request(0;16)],
        (range(1;10) as $round | [request($round;16),request($round;768)])' >requests
    coproc ENGINE { "$host" run test.json; }
    local pid=$ENGINE_PID send=${ENGINE[1]} recv=${ENGINE[0]} i=0
    while read -r line; do
        ((++i))
        printf '%s\n' "$line" >&"$send"
        read -r -t 120 reply <&"$recv"
        printf '%s\n' "$reply"
        if ((i>2)); then
            read -r -t 120 reply <&"$recv"
            printf '%s\n' "$reply"
        fi
    done <requests >replies
    exec {send}>&-
    wait "$pid"
    jq -se 'sort_by(.id) | if length!=20 or any(.[]; (.ok.token_ids|length)!=10 or
        .trace[-1].phase!="decode") then error("invalid result") else . end' replies >sorted
    jq -c 'map([.id,.ok.token_ids])' sorted >ids
    if test -f reference; then cmp reference ids >&2; else cp ids reference; fi
    jq -ce --arg mode "$mode" --arg model "$name" --argjson pass "$pass" '
        . as $all | range(2;10) as $r | $all[$r*2:($r+1)*2] as $pair |
        $pair[0].trace as $short | $pair[1].trace as $long |
        if [$pair[].id]!=[($r|tostring)+"-16",($r|tostring)+"-768"] then error("unexpected ids") else . end |
        {model:$model,mode:$mode,pass:$pass,round:$r,
         joint:([$short[]|select(.phase=="decode")|.dispatch_us as $t|
            select(any($long[]; .phase=="prefill" and .dispatch_us==$t))]|length),
         pair_us:(($pair|map(.trace[-1].finish_us)|max)-($pair|map(.request_accepted_us)|min)),
         short_us:($short[-1].finish_us-$pair[0].request_accepted_us),
         gap_us:([range(1;($short|length)) as $j|$short[$j].finish_us-$short[$j-1].finish_us]|max),
         long_first_us:(([$long[]|select(.tokens>0)][0].finish_us)-$pair[1].request_accepted_us)}' sorted
}
for mode in separate shared adaptive slice; do run "$mode" 1; done
for mode in slice adaptive shared separate; do run "$mode" 2; done
