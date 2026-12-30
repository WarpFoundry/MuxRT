#!/usr/bin/env bash
# Observe a separately verified, loopback-only development service.
set -euo pipefail
[[ $# == 2 && $1 =~ ^[1-9][0-9]{0,4}$ && $1 -le 65535 ]] || exit 2
here=$(dirname "$(realpath -e "$0")")
url=http://127.0.0.1:$1
panel=$2
digest=$(sha256sum <"$panel" | cut -d' ' -f1)
[[ $digest == 1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ]]
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
get() { curl -q --noproxy '*' --max-time 90 -fsS "$@"; }
snapshot() {
    get "$url/v1/models" | jq -ecS '
      .data|select(length==1)|.[0]|select(.id=="reference" and .owned_by=="local"
        and .root=="Qwen4-35B-A3B-FP4-Local" and .max_model_len==2048
        and (.flare|.vocab_size==248320 and .max_concurrency==1 and .prefill_chunk_size==512
          and (.sampling_defaults|.temperature==1 and .top_p==1 and .top_k==1
            and .repetition_penalty==1 and .presence_penalty==0 and .frequency_penalty==0 and .min_p==0)))'
    get "$url/metrics" | awk '
      $1=="flare_speculative_draft_tokens" {draft++; if ($2!="0") exit 1}
      /^flare_sampling_parameter_clamped_total\{/ {print; count++}
      END {if (draft!=1 || count!=7) exit 1}'
}
snapshot >"$tmp/before"
for id in 393 212; do
    jq -ce --argjson id "$id" '
      [.rows[]|select(.id==$id)]|select(length==1)|.[0]|
      {model:"reference",prompt:.tokens,temperature:1,top_k:1,top_p:1,seed:0,
       max_tokens:1,ignore_eos:true,stream:false,logprobs:5,return_tokens_as_token_ids:true}' "$panel" >"$tmp/input"
    for _ in {1..12}; do
        get -H 'Content-Type: application/json' --data-binary @"$tmp/input" "$url/v1/completions" |
          jq -ec --slurpfile req "$tmp/input" '
            select(.usage.prompt_tokens==($req[0].prompt|length) and .usage.completion_tokens==1
              and (.timings.draft_n//0)==0 and (.choices|length)==1)|
            .choices[0].logprobs as $p|{pred:$p.tokens[0],score:$p.token_logprobs[0],
              top:$p.top_logprobs[0],cache:.timings.cache_n}'
    done >"$tmp/$id"
done
snapshot >"$tmp/after"
cmp "$tmp/before" "$tmp/after"
jq -n --arg digest "$digest" --slurpfile a "$tmp/393" --slurpfile b "$tmp/212" '
  {panel_sha256:$digest,runs:[{id:393,observations:$a},{id:212,observations:$b}]}' >"$tmp/result"
jq -e -f "$here/repeatability.jq" "$tmp/result" >&2
cat "$tmp/result"
