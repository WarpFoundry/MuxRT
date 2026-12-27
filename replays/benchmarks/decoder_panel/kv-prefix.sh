#!/usr/bin/env bash
# Check complete-page reuse, two concurrent readers and cache isolation.
set -euo pipefail
[[ $# == 2 || ( $# == 3 && $3 == host ) ]] || { echo "expected HOST CHECKPOINT [host]" >&2; exit 2; }
host=$(realpath -e "$1")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference MUXRT_CACHE=$tmp/cache MUXRT_TIMING_CACHE=0
"$host" import "$2" "$tmp/model" --context-tokens 1024 --max-sessions 2 >&2
cd "$tmp/model"
file=package/muxrt_model.json
cp "$file" orig
tier=false
if [[ $# == 3 ]]; then tier=true; fi
jq --argjson tier "$tier" '
    def enable: .worker_options.kv_prefix_entries=1 |
        if $tier then .worker_options.kv_prefix_host_mib=64 else . end;
    .targets.cuda |= (if type=="array" then map(enable) else enable end)' orig >"$file"
name=$(jq -er .model orig)
jq -cn --arg name "$name" '
    def request($id;$tail;$kind):
        {id:$id,model:$name,task:"generate",trace:true,input:{
          input_ids:[range(512)|if .<384 then 100+. else 100+.+$tail*233 end],
          max_new_tokens:8,temperature:0,top_k:1}} |
        if $kind=="full" then . else
            .input.kv_prefix={tokens:384,scope:"A",store:($kind=="write")} end;
    [request("warm";0;"full")],
    [request("readonly";0;"read")],
    [request("publish";0;"write")],
    [request("scope";0;"read")|.input.kv_prefix.scope="B"],
    [request("changed";0;"read")|.input.input_ids[0]=987],
    [request("changed-reference";0;"full")|.input.input_ids[0]=987],
    (range(12) as $i | (if $i%2==0 then ["full","miss","hit"] else ["hit","miss","full"] end)[] as $mode |
       [request(($mode+"-"+($i|tostring));($i%2);(if $mode=="full" then "full" else "read" end)) |
        if $mode=="miss" then .input.kv_prefix.scope="B" else . end]),
    [request("parallel-0";0;"read"),request("parallel-1";1;"read")],
    [request("replace";0;"write")|.input.kv_prefix.scope="B"],
    [request("evicted";0;"read")],
    [request("new-hit";0;"read")|.input.kv_prefix.scope="B"],
    [range(2) as $i | request(("pressure-"+($i|tostring));0;"full") |
        .input.input_ids+=[range(512)|700+.] | .input.max_new_tokens=1],
    [request("after-pressure";0;"read")|.input.kv_prefix.scope="B"]' >requests
coproc ENGINE { "$host" run deploy.json; }
pid=$ENGINE_PID send=${ENGINE[1]} recv=${ENGINE[0]}
while read -r group; do
    printf '%s\n' "$group" >&"$send"
    read -r -t 120 reply <&"$recv"
    printf '%s\n' "$reply"
    if [[ $group == *parallel-0* || $group == *pressure-0* ]]; then
        read -r -t 120 reply <&"$recv"
        printf '%s\n' "$reply"
    fi
done <requests >replies
exec {send}>&-
wait "$pid"
jq -nce --argjson tier "$tier" --slurpfile a requests --slurpfile b replies --arg model "$name" '
    ($a|flatten(1)|sort_by(.id)) as $req |
    if ($req|map(.id))!=($b|map(.id)|sort) or any($b[]; (.ok.token_ids|length)!=(if .id|startswith("pressure-") then 1 else 8 end))
        then error("response mismatch") else . end |
    ($b|INDEX(.id)) as $r |
    [ $req[] | .id as $id | $r[$id] as $row |
      (if $id|startswith("pressure-") then "pressure-0" elif $id=="changed" or $id=="changed-reference" then "changed-reference"
       elif .input.input_ids[-1]==611 then "full-0" else "full-1" end) as $ref |
      (if $tier and ($id=="evicted" or $id=="after-pressure") then 384 else 0 end) as $restored |
      (if $restored>0 or ($id|test("^(hit-|parallel-|new-hit)")) then 384 else 0 end) as $expected |
      ([$row.trace[]|select(.phase=="prefill")]) as $pre |
      if ($row.ok.token_ids != $r[$ref].ok.token_ids) then error("output mismatch \($id) vs \($ref)")
      elif ($pre|length)==0 or any($pre[]; (.resources.reused_tokens//0)!=$expected
          or (.resources.restored_tokens//0)!=$restored or (.resources.prefix_host_bytes//0)>67108864)
        or ($pre|map(.work.count)|add)!=(.input.input_ids|length)-$expected
        or ($id=="after-pressure" and $row.trace[-1].resources.prefix_evictions!=2)
        or ($id=="replace" and $row.trace[-1].resources.prefix_evictions!=1)
        or (($id|test("^(parallel-|pressure-)")) and $pre[0].batch_width!=2)
      then error("reuse mismatch \($id)") else
      {id:$id,reused:$expected,prefill_ms:($pre|map(.ms)|add),elapsed_ms:$row.elapsed_ms} +
        (if $tier then {restored:$restored} else {} end) end
    ] | {model:$model,requests:length,generated_positions:([$b[].ok.token_ids|length]|add),samples:.}'
