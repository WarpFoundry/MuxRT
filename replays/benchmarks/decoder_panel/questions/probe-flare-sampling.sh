#!/usr/bin/env bash
# Diagnostic only. Keep sampled IDs and raw top scores distinct.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected PORT PANEL.json' >&2;exit 2; }
port=$1 panel=$2
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
case $(sha256sum <"$panel"|cut -d' ' -f1) in
  1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775|ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac) ;;
  *) echo 'unknown panel' >&2;exit 2 ;;
esac
jq -c '.rows[]|{id,tokens}' "$panel" | while IFS= read -r row;do
    jq -c '{model:"reference",prompt:.tokens,temperature:0.7,top_k:20,top_p:0.95,seed:0,
        max_tokens:1,ignore_eos:true,stream:false,logprobs:5,return_tokens_as_token_ids:true}' <<<"$row" |
        curl -q --noproxy '*' --max-time 360 --fail-with-body -sS -H 'Content-Type: application/json' \
            --data-binary @- "http://127.0.0.1:$port/v1/completions" |
        jq -ec --argjson row "$row" '
          if .error!=null or .usage.prompt_tokens!=($row.tokens|length) or
             .timings.cache_n!=0 or (.timings.draft_n//0)!=0 or .usage.completion_tokens!=1
          then error("bad response for \($row.id)") else {id:$row.id,prompt:$row.tokens,response:.} end'
done
