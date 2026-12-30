#!/usr/bin/env bash
# Repeat fixed token sequences on a separately verified local GB206 deployment.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[1-9][0-9]{0,4}$ && $1 -le 65535 ]] || exit 2
url=http://127.0.0.1:$1
panel=$2 mode=$3
[[ $mode == prefix || $mode == edge || $mode == short ]] || exit 2
[[ $(sha256sum <"$panel"|cut -d' ' -f1) == 1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ]]
root=Qwen4-35B-A3B-FP4-Local context=2048 draft=0
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
get() { curl -q --noproxy '*' --max-time 90 -fsS "$@"; }
snapshot() {
    get "$url/v1/models" | jq -ecS --argjson draft "$draft" --arg root "$root" --argjson context "$context" '
      .data|select(length==1)|.[0]|select(.owned_by=="local" and .id=="reference" and .root==$root
        and .max_model_len==$context and .flare.vocab_size==248320 and .flare.max_concurrency==1 and .flare.prefill_chunk_size==512)'
    get "$url/metrics" | awk -v draft="$draft" '
      $1=="flare_speculative_draft_tokens" {n++; if (NF!=2 || $2 !~ /^[01]$/ || $2!=draft) exit 1}
      /^flare_sampling_parameter_clamped_total\{/ {if (NF!=2 || $2 !~ /^[0-9]+$/ || seen[$1]++) exit 1;print; k++}
      END {if (n!=1 || k!=7) exit 1}'
}
snapshot >"$tmp/before"
counters() {
    get "$url/metrics" | awk '
      /^flare_http_requests_total\{api="completions"\}/ {c=$2}
      /^flare_graph_launches_total\{kind="prefill"\}/ {p=$2}
      /^flare_async_transfer_bytes_host_to_dev_total\{channel="tiered_moe",rank="0"\}/ {b=$2}
      /^flare_async_transfer_last_error\{channel="tiered_moe",rank="0"\}/ {e=$2}
      END {if(c==""||p==""||b==""||e==""||e!=0) exit 1;print c,p,b}'
}
if [[ $mode != prefix ]];then read -r prev graphs bytes < <(counters);fi
jq -c --arg mode "$mode" -f "$(dirname "$0")/inputs.jq" "$panel" |
while IFS= read -r item;do
    body=$(jq -c '{model:"reference",prompt:.[3],seed:0,max_tokens:1,ignore_eos:true,
        stream:false,logprobs:5,return_tokens_as_token_ids:true,temperature:1,top_k:1,top_p:1}' <<<"$item")
    if [[ -n ${TRACE_CLOCK:-} ]];then start=$("$TRACE_CLOCK");fi
    reply=$(get -H 'Content-Type: application/json' --data-binary "$body" "$url/v1/completions")
    if [[ -n ${TRACE_CLOCK:-} ]];then finish=$("$TRACE_CLOCK"); echo "$start $finish" >&3;fi
    transfer=null
    if [[ $mode != prefix ]];then
        read -r completed prefills total < <(counters)
        ((completed==prev+1 && prefills==graphs+1 && total>=bytes))
        transfer=$((total-bytes))
        prev=$completed graphs=$prefills bytes=$total
    fi
    jq -ec --argjson item "$item" --argjson transfer "$transfer" '
      $item[2] as $n |
      select(.error==null and (.choices|length)==1 and .usage.prompt_tokens==$n and
          .usage.completion_tokens==1 and .timings.prompt_n==$n and .timings.predicted_n==1) |
      .choices[0].logprobs as $p |
      {n:$n,repeat:$item[1],pred:$p.tokens[0],score:$p.token_logprobs[0],
       top:$p.top_logprobs[0],cache:.timings.cache_n,drafts:(.timings.draft_n//0),ms:.timings.prompt_ms} +
       (if $transfer==null then {} else {kind:$item[0],bytes:$transfer} end)' <<<"$reply"
done
snapshot >"$tmp/after"
cmp "$tmp/before" "$tmp/after"
