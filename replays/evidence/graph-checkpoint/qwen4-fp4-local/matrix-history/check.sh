#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
bash inputs.sh >"$tmp/requests"
verify(){ jq -esc --slurpfile requests "$tmp/requests" -f check-history.jq; }
gzip -dc strict.jsonl.gz |verify >"$tmp/ref"
jq -c '.[0:9]' "$tmp/ref" >"$tmp/original"
for f in reference specialized;do
    jq -cs 'map([.token_ids,.logits,.verified_positions,.verified_width])' "$f.jsonl" |cmp - "$tmp/original"
done
gzip -dc extra.jsonl.gz |jq -cs 'map([.token_ids,.logits,.verified_positions,.verified_width])' |cmp - <(jq -c '.[9:]' "$tmp/ref")
jq -e 'map(.[2]*.[3])|add==39482880' "$tmp/ref"
for run in s2 s3; do
    gzip -dc s1.jsonl.gz "$run.jsonl.gz" |jq -es \
        --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq
    gzip -dc "$run.jsonl.gz" |jq -c '[.token_ids,.logits]' |
        cmp - <(gzip -dc s1.jsonl.gz |jq -c '[.token_ids,.logits]')
done
gzip -dc live.jsonl.gz |jq -c '[.token_ids,.logits]' |
    cmp - <(gzip -dc qual.jsonl.gz |jq -c '[.token_ids,.logits]')
gzip -dc live.jsonl.gz |jq -es -f ../joint-prefill/picks.jq |
    jq -e --slurpfile a ../gb206-replay/first-questions.json --slurpfile b ../gb206-replay/second-questions.json \
        --slurpfile labels ../routed-batches/questions-tokens.json '
    . as $pred | $labels[0].rows as $rows |
    if ($rows|map(first))!=($a[0]|map(first)) or ($rows|map(first))!=($b[0]|map(first)) or ($rows|length)!=384
    then error("order") else . end |
    [range(384) as $q|$rows[$q][1] as $y|
       {ok:($pred[$q]==$y),a:($a[0][$q][1]==$y),b:($b[0][$q][1]==$y)}] |
    [(map(select(.ok))|length),(map(select((.ok|not) and .a))|length),
     (map(select((.ok|not) and .b))|length),(map(select((.ok|not) and .a and .b))|length)]==[247,15,12,8]'
gzip -dc service.jsonl.gz |jq -es --slurpfile native <(gzip -dc s3.jsonl.gz) \
    --slurpfile requests <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f service.jq
for file in ../routed-activation/candidate.jsonl.gz live.jsonl.gz;do
    gzip -dc "$file"|jq -es -f ../joint-prefill/picks.jq
done |jq -es --slurpfile questions <(gzip -dc ../request-graphs/requests.jsonl.gz) \
    --slurpfile labels ../routed-batches/questions-tokens.json -f lengths.jq
