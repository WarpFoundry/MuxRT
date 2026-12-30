#!/usr/bin/env bash
# One-token diagnostic for two separately verified Flare deployments.
set -euo pipefail
[[ $# == 4 && $1 =~ ^[1-9][0-9]{0,4}$ && $1 -le 65535 ]] || exit 2
url=http://127.0.0.1:$1
profile=$2 schedule=$3 panel=$4
here=$(dirname "$(realpath -e "$0")")
case $(sha256sum <"$panel"|cut -d" " -f1) in
    1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775) split=questions ;;
    ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac) split=holdout ;;
    *) exit 2 ;;
esac
case $profile in
    signed) root=nvidia/Qwen4-35B-A3B-FP4-Local context=4096 draft=1
        sampling='{"temperature":0.7,"top_k":20,"top_p":0.95}' ;;
    development) root=Qwen4-35B-A3B-FP4-Local context=2048 draft=0
        sampling='{"temperature":1,"top_k":1,"top_p":1}' ;;
    *) exit 2 ;;
esac
case $schedule in
    panel) [[ $profile == development ]] ;;
    blocks) [[ $split == questions ]]; ids=(); for id in 393 212;do for _ in {1..12};do ids+=("$id");done;done ;;
    cycle) [[ $split == questions ]]; ids=(); for _ in {1..12};do ids+=(393 212 220 355 602 670 379);done ;;
    *) exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
get() { curl -q --noproxy '*' --max-time 90 -fsS "$@"; }
snapshot() {
    get "$url/v1/models" | jq -ecS --argjson draft "$draft" --arg root "$root" --argjson context "$context" '
      .data|select(length==1)|.[0]|select(.owned_by=="local" and .id=="reference" and .root==$root
        and .max_model_len==$context and .flare.vocab_size==248320 and .flare.max_concurrency==1 and .flare.prefill_chunk_size==(if $draft==0 then 512 else 4096 end))'
    get "$url/metrics" | awk -v draft="$draft" '
      $1=="flare_speculative_draft_tokens" {n++; if (NF!=2 || $2 !~ /^[01]$/ || $2!=draft) exit 1}
      /^flare_sampling_parameter_clamped_total\{/ {if (NF!=2 || $2 !~ /^[0-9]+$/ || seen[$1]++) exit 1;print; k++}
      END {if (n!=1 || k!=7) exit 1}'
}
snapshot >"$tmp/before"
if [[ $schedule == panel ]];then
    validator="$here/../../../../benchmarks/decoder_panel/questions/flare-result.jq"
    jq -c '.rows[]|{id,tokens}' "$panel" | while IFS= read -r row;do
        jq -c --argjson sampling "$sampling" '
          {model:"reference",prompt:.tokens,seed:0,max_tokens:1,ignore_eos:true,
           stream:false,logprobs:5,return_tokens_as_token_ids:true}+$sampling' <<<"$row" |
          get -H 'Content-Type: application/json' --data-binary @- "$url/v1/completions" |
          jq -ec --argjson row "$row" -f "$validator" |
          jq -ec '[.id,.token_ids[0]]'
    done >"$tmp/stream"
    snapshot >"$tmp/after"
    cmp "$tmp/before" "$tmp/after"
    jq -es --slurpfile ref "$here/../routed-batches/$split-tokens.json" '
      select(length==384 and map(.[0])==($ref[0].rows|map(.[0])))' "$tmp/stream"
    exit
fi
for id in "${ids[@]}";do
    jq -ec --argjson id "$id" --argjson sampling "$sampling" '
      [.rows[]|select(.id==$id)]|select(length==1)|.[0]|
      {model:"reference",prompt:.tokens,seed:0,max_tokens:1,ignore_eos:true,
       stream:false,logprobs:5,return_tokens_as_token_ids:true}+$sampling' "$panel" |
      get -H 'Content-Type: application/json' --data-binary @- "$url/v1/completions" |
      jq -ec --argjson id "$id" --slurpfile panel "$panel" '
        select(.error==null and (.choices|length)==1 and .usage.prompt_tokens==
          ([$panel[0].rows[]|select(.id==$id).tokens|length][0])
          and .usage.completion_tokens==1 and .timings.prompt_n==.usage.prompt_tokens
          and .timings.predicted_n==1 and .timings.cache_n==0 and (.timings.draft_n//0)==0)|
        .choices[0].logprobs as $p |{id:$id,pred:$p.tokens[0],score:$p.token_logprobs[0],
          top:$p.top_logprobs[0],cache:.timings.cache_n,drafts:(.timings.draft_n//0),ms:.timings.prompt_ms}'
done >"$tmp/stream"
snapshot >"$tmp/after"
cmp "$tmp/before" "$tmp/after"
jq -ces --arg profile "$profile" --arg schedule "$schedule" -f "$here/report.jq" "$tmp/stream" >&2
cat "$tmp/stream"
