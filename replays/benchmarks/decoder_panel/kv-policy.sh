#!/usr/bin/env bash
# Compare retention under repeated prefixes, scans and a change of working set.
set -euo pipefail
[[ $# == 2 || ( $# == 3 && $3 == host ) ]] || { echo "expected HOST CHECKPOINT [host]" >&2; exit 2; }
variant=${3:-cost}
host=$(realpath -e "$1")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference MUXRT_CACHE=$tmp/cache MUXRT_TIMING_CACHE=0
"$host" import "$2" "$tmp/model" --context-tokens 1024 --max-sessions 2 >&2
cd "$tmp/model"
file=package/muxrt_model.json
cp "$file" orig
name=$(jq -er .model orig)
jq -cn --arg name "$name" '
  def req($id;$key;$cache):
    {id:$id,model:$name,task:"generate",trace:true,input:{
      input_ids:[range(512)|100+.+$key*512],max_new_tokens:4,temperature:0,top_k:1}}
    | if $cache then .input.kv_prefix={tokens:384,scope:"local",store:true} else . end;
  (range(9) as $i | [req("control-\($i)";$i;false)]),
  ([{phase:"repeat",keys:([0,0,0,0]+[range(6)|1,2,0])},
    {phase:"shift",keys:[range(6)|3,4]},
    {phase:"scan",keys:[range(2)|5,6,7,8]}][] |
    .phase as $p | .keys | to_entries[] | [req("\($p)-\(.key)-\(.value)";.value;true)])' >requests

for policy in lru "$variant"; do
    jq --arg p "$policy" '
      def enable: .worker_options += {kv_prefix_entries:2}
        | if $p=="host" then .worker_options.kv_prefix_host_mib=512
          else .worker_options.kv_prefix_policy=$p end;
      .targets.cuda |= (if type=="array" then map(enable) else enable end)' orig >"$file"
    coproc ENGINE { "$host" run deploy.json; }
    pid=$ENGINE_PID send=${ENGINE[1]} recv=${ENGINE[0]}
    while read -r group; do
        printf '%s\n' "$group" >&"$send"
        read -r -t 120 reply <&"$recv"
        printf '%s\n' "$reply"
    done <requests >"$policy"
    exec {send}>&-
    wait "$pid"
done
jq -nce --arg model "$name" --slurpfile req requests --slurpfile a lru --slurpfile b "$variant" --arg variant "$variant" '
  ($a|INDEX(.id)) as $ref |
  def check($rows):
    if ($rows|map(.id))!=($req|map(.[0].id)) or
        any($rows[]; (.ok.token_ids|length)!=4 or
            .ok.token_ids!=$ref["control-"+(.id|split("-")|last)].ok.token_ids)
      then error("generation mismatch") else . end;
  def trace($rows): [$rows[] | select(.id|startswith("control-")|not) |
    [.trace[]|select(.phase=="prefill")] as $pre |
    $pre[0].resources.reused_tokens as $n |
    if ($n!=0 and $n!=384) or ($pre|map(.work.count)|add)!=512-$n
    then error("prefill mismatch") else
    {id,reused:$n,prefill_ms:($pre|map(.ms)|add),elapsed_ms} +
    (if $variant=="host" then
       {restored:($pre[0].resources.restored_tokens//0),
        host_bytes:(.trace[-1].resources.prefix_host_bytes//0)}
     else {} end) end];
  check($a)|check($b)|
  {model:$model,requests_per_policy:($a|length),lru:trace($a),($variant):trace($b)} |
  if ([.lru[]|select(.id|startswith("repeat-"))|.reused]|add)!=1152 or
     ([.[$variant][]|select(.id|startswith("repeat-"))|.reused]|add)<=1152
    then error("expected reuse under churn") else . end |
  if $variant=="host" then
    if any(.lru[]; .restored!=0 or .host_bytes!=0) or
       any(.host[]; .host_bytes>536870912 or
           .restored!=(if (.id|test("^repeat-([6-9]|1[0-9]|2[01])-|^scan-[4-7]-")) then 384 else 0 end)
           or .reused!=(if (.id|test("^repeat-[1-3]-|^shift-([2-9]|1[01])-")) then 384 else .restored end))
    then error("unexpected host restoration") else . end
  else . end'
