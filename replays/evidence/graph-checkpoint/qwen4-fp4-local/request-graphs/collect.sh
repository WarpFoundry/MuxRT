#!/usr/bin/env bash
# Preserve the frozen probe's request and validation. Add per-request
# graph offsets plus the top scores before discarding the service reply.
set -euo pipefail
[[ $# == 3 || ( $# == 4 && $4 == order ) ]] || { echo 'expected PORT QUESTIONS.json OBSERVER_LOG [order]' >&2; exit 2; }
port=$1 panel=$2 trace=$3
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
[[ $(sha256sum <"$panel"|cut -d' ' -f1) == 1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ]]
url=http://127.0.0.1:$port
here=$(dirname "$(realpath -e "$0")")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
snapshot(){
    curl -q --noproxy '*' -fsS --max-time 10 "$url/v1/models" >"$tmp/models"
    curl -q --noproxy '*' -fsS --max-time 10 "$url/metrics" |
        jq -Rsc --slurpfile models "$tmp/models" '{model:"reference",models:$models[0],metrics:.}' |
        jq -ecS --arg profile local-flare -f "$here/../../../../benchmarks/decoder_panel/questions/reference.jq"
}
snapshot >"$tmp/before"
validator="$here/../../../../benchmarks/decoder_panel/questions/flare-result.jq"
passes=(1 2)
if [[ ${4:-} == order ]];then
    passes=(1)
    jq -c -f "$here/../request-order/order.jq" "$panel" >"$tmp/requests"
else
    jq -c '.rows[]|{id,tokens}' "$panel" >"$tmp/requests"
fi
for pass in "${passes[@]}";do
    while IFS= read -r row;do
        start=$(wc -l <"$trace")
        jq -c '{model:"reference",prompt:.tokens,seed:0,max_tokens:1,ignore_eos:true,
            stream:false,logprobs:5,return_tokens_as_token_ids:true,temperature:1,top_k:1,top_p:1}' <<<"$row" |
            curl -q --noproxy '*' --max-time 90 -fsS -H 'Content-Type: application/json' \
                --data-binary @- "$url/v1/completions" >"$tmp/response"
        end=$(wc -l <"$trace")
        jq -ec --argjson row "$row" -f "$validator" "$tmp/response" |
            jq -ec --argjson start "$start" --argjson stop "$end" --argjson pass "$pass" \
              --slurpfile response "$tmp/response" '
              {pass:$pass,id,tokens:(.input_ids|length),start:$start,end:$stop,pick:.token_ids[0],
               top:$response[0].choices[0].logprobs.top_logprobs[0]}'
    done <"$tmp/requests"
    snapshot |cmp - "$tmp/before"
done
cat "$tmp/before" >&2
