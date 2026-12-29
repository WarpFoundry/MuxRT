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

# Exercise both HTTP responses without contacting a server.
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
profile=../../../evidence/graph-checkpoint/qwen4-fp4-local/flare-local
jq '{data:[.]}' "$profile/service.json" >"$tmp/models"
cp "$profile/metrics.txt" "$tmp/metrics"
cat >"$tmp/curl" <<'STUB'
#!/usr/bin/env bash
set -eu
case ${!#} in
    */v1/models) cat "$(dirname "$0")/models" ;;
    */metrics) cat "$(dirname "$0")/metrics" ;;
    *) exit 1 ;;
esac
STUB
chmod +x "$tmp/curl"
snapshot() { PATH="$tmp:$PATH" bash check-reference.sh 1 reference; }
if snapshot >/dev/null 2>&1;then echo 'accepted sampled profile' >&2; exit 1;fi
jq '.data[0].flare |= (.sampling_defaults.top_k=1 | del(.sampling_ranges.temperature) | .sampling_defaults.temperature=1 |
    .sampling_ranges.top_p.max=1)' "$tmp/models" >"$tmp/greedy"
mv "$tmp/greedy" "$tmp/models"
if snapshot >/dev/null 2>&1;then echo 'accepted drafts' >&2;exit 1;fi
sed -i 's/draft_tokens 1/draft_tokens 0/' "$tmp/metrics"
before=$(snapshot)
sed -i '/"temperature"/s/ 11$/ 12/' "$tmp/metrics"
after=$(snapshot)
[[ $before != "$after" ]]
sed -i '/"temperature"/d' "$tmp/metrics"
if snapshot >/dev/null 2>&1;then echo 'accepted incomplete counters' >&2;exit 1;fi
