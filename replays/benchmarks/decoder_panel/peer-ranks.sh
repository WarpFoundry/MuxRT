#!/usr/bin/env bash
# Untimed diagnostic on a dedicated greedy peer. Keep full rankings separate
# from the paired timing path, which requests a single top score.
set -euo pipefail
panel=${1:?quality panel}
port=${2:?loopback port}
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
base="http://127.0.0.1:$port"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
get() { curl --noproxy '*' --max-time 60 -fsS "$@"; }
clamps() {
    get "$base/metrics" | awk '/^flare_sampling_parameter_clamped_total\{parameter="(temperature|top_k|top_p)"\} [0-9]+$/ {
        if(seen[$1]++) exit 1; print; n++ } END { if(n!=3) exit 1 }' | sort
}
clamps >"$work/before"
jq -ce '(.rows[],(.rows|reverse[]))|
    {model:"reference",prompt:.tokens,temperature:1,top_k:1,top_p:1,max_tokens:1,ignore_eos:true,
     stream:true,logprobs:16,return_tokens_as_token_ids:true,stream_options:{include_usage:true}}' \
    "$panel" >"$work/requests"
while IFS= read -r payload; do
    get "$base/v1/completions" -H 'Content-Type: application/json' --data-binary "$payload" >"$work/reply"
    awk '/^data: / { if(done) exit 1; if($0=="data: [DONE]") done=1; else print substr($0,7) }
         END { if(!done) exit 1; print "null" }' "$work/reply" >>"$work/events"
done <"$work/requests"
clamps | cmp - "$work/before"
jq -cs --slurpfile requests "$work/requests" '
    def id: if test("^token_id:[0-9]+$") then ltrimstr("token_id:")|tonumber else error("invalid ID") end;
    def valid: type=="number" and isfinite and .<=0;
    [foreach .[] as $event ([]; if $event==null then {reply:.} elif type=="object" then [$event] else .+[$event] end;
        select(type=="object")|.reply)] |
    if length!=($requests|length) then error("missing replies") else to_entries[] end |
    .key as $i | .value |
    [.[]|.choices[]|.logprobs|select(.!=null)] as $l |
    if any(.[];.error!=null) or ([.[]|.usage|select(.!=null)|[.prompt_tokens,.completion_tokens,.prompt_tokens_details.cached_tokens]]
       !=[[($requests[$i].prompt|length),1,0]]) or ($l|length)!=1 or
       any([$l[0].tokens,$l[0].token_logprobs,$l[0].top_logprobs][];length!=1)
    then error("invalid usage or score count") else $l[0] end |
    {token:(.tokens[0]|id),lp:.token_logprobs[0],top:(.top_logprobs[0]|to_entries|map([(.key|id),.value])|sort_by(-.[1],.[0]))} |
    .token as $winner |
    if (.top|length)!=16 or (.top|unique_by(.[0])|length)!=16 or any(.top[];.[1]|valid|not) or
       .lp!=.top[0][1] or [.top[]|select(.[0]==$winner)|.[1]]!=[.lp]
    then error("invalid greedy ranking") else . end' "$work/events"
