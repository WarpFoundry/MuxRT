#!/usr/bin/env bash
# Run a frozen Qwen4 panel against an installed MuxRT deployment.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected HOST DEPLOYMENT PANEL.json' >&2; exit 2; }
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
        else {id:($req.id|tonumber),input_ids:$req.input.input_ids,token_ids:.ok.token_ids} end
    ' <<<"$reply"
    count=$((count+1))
done < <(jq -c --arg name "$name" '.rows[]|{id:(.id|tostring),task:"generate",model:$name,
    input:{input_ids:.tokens,max_new_tokens:1,temperature:0,top_k:1}}' "$panel")
exec {writer}>&-
wait "$pid"
[[ $count == 384 ]]
