#!/usr/bin/env bash
# Isolated diagnostic only. No concurrent clients. A prefill launch count
# does not identify the capacity of a specific graph or its actual split.
set -euo pipefail
labels=${1:?labels}
port=${2:?loopback port}
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
base="http://127.0.0.1:$port"
get() { curl --noproxy '*' --max-time 60 -fsS "$@"; }
count() {
    get "$base/metrics" | awk '/^flare_graph_launches_total\{kind="prefill"\} / && $2~/^[0-9]+$/ {v=$2;n++} END{if(n!=1)exit 1;print v}'
}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -ce '[.rows[]|select((.tokens|length)>512)]|select(length>0)[]' "$labels" >"$work/long"
for round in {1..6}; do
    while read -r item; do
        before=$(count)
        jq -c '{model:"reference",prompt:.tokens,temperature:1,top_k:1,top_p:1,max_tokens:1,ignore_eos:true,
                stream:true,logprobs:1,return_tokens_as_token_ids:true,stream_options:{include_usage:true}}' <<<"$item" |
            get "$base/v1/completions" -H 'Content-Type: application/json' --data-binary @- >"$work/reply"
        after=$(count)
        grep -q '^data: \[DONE\]' "$work/reply"
        sed -n 's/^data: \({.*}\)$/\1/p' "$work/reply" |
            jq -se --argjson row "$item" --argjson round "$round" --argjson launches "$((after-before))" '
                [.[]|.choices[]|.logprobs|select(.!=null)] as $s |
                if ($s|length)!=1 or $launches<1 or
                   ([$s[0].top_logprobs[0][]]|max)!=$s[0].token_logprobs[0] or
                   ([.[]|.usage.prompt_tokens|select(.!=null)]!=[($row.tokens|length)]) or
                   ($s[0].token_logprobs[0]|type)!="number" then error("invalid capture") else
                   {id:$row.id,length:($row.tokens|length),round:$round,prefill_launches:$launches,
                    token:($s[0].tokens[0]|ltrimstr("token_id:")|tonumber),logprob:$s[0].token_logprobs[0]} end' >>"$work/log"
    done <"$work/long"
done
jq -s '.' "$work/log"
