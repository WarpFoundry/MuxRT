#!/usr/bin/env bash
# Test warm dispatch estimates across independent hosts on the same device.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "expected HOST CHECKPOINT [CHECKPOINT...]" >&2; exit 2; }
host=$(realpath -e "$1")
shift
panel=$(dirname "$(realpath -e "$0")")/../../evidence/graph-checkpoint/hyperflare-baseline/samples.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference MUXRT_CACHE=$work/cache
cache=$MUXRT_CACHE/dispatch-v1
shopt -s nullglob
n=0
for source in "$@"; do
    ((++n))
    dir=$work/$n
    "$host" import "$source" "$dir" --context-tokens 1024 --max-sessions 1 >&2
    name=$(jq -er .model "$dir/package/muxrt_model.json")
    jq -c --arg name "$name" '.samples | to_entries[] |
        {id:(.key|tostring),model:$name,task:"generate",trace:true,
         input:{input_ids:.value.prompt,max_new_tokens:4,temperature:0,top_k:1}}' "$panel" >"$work/requests"
    run() {
        MUXRT_TIMING_CACHE="$1" "$host" run "$dir/deploy.json" <"$work/requests" |
        jq -cse 'sort_by(.id|tonumber) | if length==30 and
            (to_entries | all(.value.id==(.key|tostring) and (.value.ok.token_ids|length)==4 and
             [.value.trace[].phase]==["prefill","decode","decode","decode"]))
            then . else error("unexpected generation") end' >"$work/$2"
    }
    run 1 first
    files=("$cache"/*.json)
    [[ ${#files[@]} == "$n" ]]
    run 1 restored
    run 0 disabled
    files=("$cache"/*.json)
    [[ ${#files[@]} == "$n" ]]
    jq -nec --arg model "$name" --slurpfile a "$work/first" --slurpfile b "$work/restored" \
        --slurpfile c "$work/disabled" '
        def initial: [.[3].trace[0],.[1].trace[0],.[2].trace[0],.[0].trace[1]]|map(.estimated_step_ms);
        def median: .[-5:]|sort|.[2];
        def expected: . as $r | [range(3) as $i | [$r[]|select((.id|tonumber)%3==$i)|.trace[0].ms]|median]
            + [([$r[].trace[]|select(.phase=="decode")|.ms]|median)];
        ($a[0]|expected) as $old | ($b[0]|initial) as $seed |
        if ([$a[0],$b[0],$c[0]]|map(map(.ok.token_ids))|unique|length)!=1
            or any([$a[0],$c[0]][]|initial[]; .!=null)
            or any(range(4); . as $i|$seed[$i]==null or (($old[$i]-$seed[$i])|fabs)>1e-8)
            or any(range(1;4); . as $i|$b[0][$i+3].trace[0].estimated_step_ms!=$b[0][$i].trace[0].ms)
            or $b[0][0].trace[2].estimated_step_ms!=$b[0][0].trace[1].ms
        then error("cache isolation, replacement or generation mismatch")
        else {model:$model,requests:30,matching_positions:120,previous_ms:$old,restored_ms:$seed} end'
done
