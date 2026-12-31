#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for name in pair shared;do
    gzip -dc "$name.jsonl.gz" |jq -es '
        if length!=429 or any(.[:45][];.error!=null or (.token_ids|length)!=16 or (.logits|length)!=16)
        then error("request coverage") else .[45:][] end' |
        jq -es -f ../joint-prefill/picks.jq |
        jq --slurpfile a ../gb206-replay/first-questions.json --slurpfile b ../gb206-replay/second-questions.json \
            --slurpfile labels ../routed-batches/questions-tokens.json -f ../mapped-promotion/retention.jq |
        jq --arg name "$name" '{($name):.}'
done |jq -s add
