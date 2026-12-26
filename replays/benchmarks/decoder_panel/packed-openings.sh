#!/usr/bin/env bash
# Exercise additive opening admission on the native single-copy BF16 worker.
set -euo pipefail
[[ $# == 2 || ($# == 3 && ${3:-} == --separate) ]] || { echo "expected HOST CHECKPOINT [--separate]" >&2; exit 2; }
host=$(realpath -e "$1")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference MUXRT_CACHE=$tmp/cache MUXRT_TIMING_CACHE=0
"$host" import "$2" "$tmp/model" --context-tokens 1024 --max-sessions 4 >&2
cd "$tmp/model"
file=package/muxrt_model.json
cp "$file" original
jq -e '.targets.cuda[] | select(.profile=="single-copy") |
       .open_batch_work.generate | (.limit>=256 and .padded==false)' original >/dev/null
jq '.models[0].profile="single-copy"' deploy.json >single.json
name=$(jq -r .model original)
# The first group of each shape warms the worker. Each subsequent group has unique IDs.
jq -cn --arg name "$name" '
  range(13) as $round | [[128,192,64,64],[32,256,96,128],[128,192,64,32],[64,64,64,64]] |
  to_entries[] | .key as $shape | .value | to_entries[] |
  .key as $row | {id:([$round,$shape,$row]|join("-")),model:$name,task:"generate",trace:true,
  input:{input_ids:[range(.value)|(.+$row*37+100)],max_new_tokens:8,temperature:0,top_k:1}}' >requests
count=1
if [[ ${3:-} == --separate ]]; then
    count=4
    cp requests lines
else
    jq -cs 'range(0;length;4) as $i | .[$i:$i+4]' requests >lines
fi
run() {
    local mode=$1 pass=$2
    jq --arg mode "$mode" '.targets.cuda |= map(if .profile=="single-copy" and $mode!="full"
        then .open_batch_work.generate |= (.limit=256|.pack=($mode=="pack")) else . end)' original >"$file"
    coproc ENGINE { "$host" run single.json; }
    local pid=$ENGINE_PID send=${ENGINE[1]} recv=${ENGINE[0]}
    while mapfile -t -n "$count" batch && (("${#batch[@]}")); do
        printf '%s\n' "${batch[@]}" >&"$send"
        for i in 1 2 3 4; do
            read -r -t 120 reply <&"$recv"
            printf '%s\n' "$reply"
        done
    done <lines >replies
    exec {send}>&-
    wait "$pid"
    jq -cse --arg mode "$mode" --argjson pass "$pass" '
       if length!=208 or any(.[]; (.ok.token_ids|length)!=8 or .trace[0].phase!="prefill")
         then error("incomplete generation") else sort_by(.id) end |
       .[] | {id,tokens:.ok.token_ids,accepted:.request_accepted_us,
         start:.trace[0].dispatch_us,finish:.trace[-1].finish_us,width:.trace[0].batch_width}' replies >compact
    jq -c '[.id,.tokens]' compact >ids
    if test -f expected; then cmp expected ids >&2; else cp ids expected; fi
    jq -cse --arg mode "$mode" --argjson pass "$pass" '
        group_by(.id|split("-")[:2])[]|sort_by(.id)|
        (.[0].id|split("-")|map(tonumber)) as $i |
        if (map(.id)|unique|length)!=4 or any(group_by(.start)[]; length!=.[0].width)
            then error("invalid opening trace") else . end |
        select($i[0]>0) | {mode:$mode,pass:$pass,round:$i[0],shape:$i[1],
        groups:(group_by(.start)|map(map(.id|split("-")[-1])|join(""))),
        elapsed_us:((map(.finish)|max)-(map(.accepted)|min)),
        wait_us:map(.start-.accepted)}' compact
}
for mode in full prefix pack; do run "$mode" 1; done
for mode in pack prefix full; do run "$mode" 2; done
