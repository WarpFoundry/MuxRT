#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
fixture='{"choices":[{"index":0,"logprobs":{"tokens":["token_id:32"],"token_logprobs":[-0.5],"top_logprobs":[{"token_id:32":-0.5}]}}],"usage":{"prompt_tokens":2,"completion_tokens":1},"timings":{"prompt_n":2,"predicted_n":1,"cache_n":0}}'
parse() { jq -ec --argjson row '{"id":12,"tokens":[10,20]}' -f flare-result.jq; }
parse <<<"$fixture" |jq -e '.id==12 and .input_ids==[10,20] and .token_ids==[32]' >/dev/null
for bad in '.timings.cache_n=1' '.timings.draft_n=2' '.usage.prompt_tokens=3' \
           '.choices[0].logprobs.top_logprobs[0]["token_id:33"]=-0.2' \
           '.choices[0].logprobs.tokens[0]="A"' 'del(.timings)';do
    if jq "$bad" <<<"$fixture" |parse >/dev/null 2>&1;then echo "accepted $bad" >&2;exit 1;fi
done
