#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for model in SmolLM2-135M-Instruct Qwen3-0.6B Qwen4; do
    jq -es --arg name "$model" '
      length==2 and .[0].model==.[1].model and
      .[0].model==(if $name=="Qwen4" then "Qwen4-35B-A3B-FP4-Local" else $name end) and
      .[0].scored==($name=="Qwen4") and .[1].scored and
      all(.[]; .scored as $scored |
        (.samples|map(.length))==[16,128,512,513,1009] and
        all(.samples[]; .full==.resumed and (.full.token_ids|length)==16 and
          .first.position==.length and .second.position==(.length+7) and
          .first.token_ids==.full.token_ids[:1] and .second.token_ids==.full.token_ids[:8] and
          (if $scored then (.full.token_logprobs|length)==16 and
            all(.full.token_logprobs[];type=="number" and isfinite and .<=0) and
            .first.token_logprobs==.full.token_logprobs[:1] and
            .second.token_logprobs==.full.token_logprobs[:8] else true end))) and
      (map([.samples[].full.token_ids])|unique|length)==1 and
      (if $name=="Qwen4" then .[0].samples==.[1].samples else true end)
    ' "$model.json" "$model-scored.json" >/dev/null
    echo "$model passed"
done
