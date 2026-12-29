#!/usr/bin/env bash
# Run a frozen Qwen4 panel against an installed MuxRT deployment.
set -euo pipefail
ranked=false
if [[ $# == 4 && $4 == --top-five ]];then ranked=true;fi
[[ $# == 3 || $ranked == true ]] || { echo 'expected HOST DEPLOYMENT PANEL.json [--top-five]' >&2; exit 2; }
host=$1 dep=$2 panel=$3
case $(sha256sum <"$panel"|cut -d' ' -f1) in
  1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775|ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac) ;;
  *) echo 'unknown question panel' >&2;exit 2 ;;
esac
name=$(jq -er .model "$dep/package/muxrt_model.json")
coproc ENGINE { MUXRT_LOCAL_STORAGE=reference "$host" run "$dep/deploy.json"; }
pid=$ENGINE_PID writer=${ENGINE[1]} reader=${ENGINE[0]}
count=0
while IFS= read -r request;do
    printf '%s\n' "$request" >&"$writer"
    IFS= read -r -t 360 reply <&"$reader"
    jq -ec --argjson req "$request" '
        if .id!=$req.id or .error!=null or (.ok.token_ids|length)!=1 then
            error("unexpected reply: "+(.|tostring))
        else {id:($req.id|tonumber),input_ids:$req.input.input_ids,token_ids:.ok.token_ids} +
            (if $req.input.top_logprobs then
                if (.ok.top_logprobs|length)!=1 or (.ok.top_logprobs[0]|length)!=5 or
                   (.ok.token_logprobs|length)!=1 or .ok.top_logprobs[0][0].token_id!=.ok.token_ids[0] or
                   .ok.top_logprobs[0][0].logprob!=.ok.token_logprobs[0] then error("missing raw scores")
                else {top:.ok.top_logprobs[0]} end
             else {} end) end
    ' <<<"$reply"
    count=$((count+1))
done < <(jq -c --arg name "$name" --argjson ranked "$ranked" '.rows[]|{id:(.id|tostring),task:"generate",model:$name,
    input:({input_ids:.tokens,max_new_tokens:1,temperature:0,top_k:1} +
        (if $ranked then {return_logprobs:true,top_logprobs:5} else {} end))}' "$panel")
exec {writer}>&-
wait "$pid"
[[ $count == 384 ]]
