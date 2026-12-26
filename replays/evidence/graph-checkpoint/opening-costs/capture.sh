#!/usr/bin/env bash
# Capture service estimates from a single installation. Only stdout is archived.
set -euo pipefail
[[ $# == 2 ]] || { echo "expected HOST CHECKPOINT" >&2; exit 2; }
host=$(realpath -e "$1")
model=$(realpath -e "$2")
panel=$(dirname "$(realpath -e "$0")")/../hyperflare-baseline/samples.json
work=$(mktemp -d)
cleanup() {
    if [[ -n ${server:-} ]]; then
        kill "$server" 2>/dev/null || :
        wait "$server" || :
    fi
    find "$work" -depth -delete
}
trap cleanup EXIT
export MUXRT_CACHE="$work/cache" MUXRT_LOCAL_STORAGE=reference
"$host" import "$model" "$work/model" --context-tokens 1024 --max-sessions 1 >&2
cd "$work/model"
name=$(jq -er .model package/muxrt_model.json)
jq '.models[0].prewarm=true' deploy.json >warm.json
socket="$work/service"
"$host" serve "$PWD/warm.json" "$socket" >&2 &
server=$!
for ((i=0;i<1200;i++)); do
    [[ ! -S $socket ]] || break
    kill -0 "$server"
    sleep .1
done
test -S "$socket"
jq -c --arg name "$name" '.samples|to_entries[]|{submit:{id:(.key|tostring),model:$name,
    task:"generate",trace:true,input:{input_ids:.value.prompt,max_new_tokens:4,temperature:0,top_k:1}}}' "$panel" |
    while IFS= read -r request; do
        printf '%s\n' "$request" | socat -t 120 - UNIX-CONNECT:"$socket"
    done >replies
jq -esc '
    if length!=60 then error("incomplete exchange") else . end |
    . as $all | range(30) as $i | $all[2*$i] as $ack | $all[2*$i+1] as $r |
    if $ack.accepted!=true or $ack.id!=($i|tostring) or $r.id!=$ack.id or
       ($r.ok.token_ids|length)!=4 or [$r.trace[].phase]!=["prefill","decode","decode","decode"]
    then error("invalid reply") else
        {ids:$r.ok.token_ids,ms:$r.trace[0].ms,estimate:$r.trace[0].estimated_step_ms}
    end' replies
