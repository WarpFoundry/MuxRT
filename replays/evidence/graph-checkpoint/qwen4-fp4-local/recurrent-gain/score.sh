#!/usr/bin/env bash
# Score the full uniform stream in fixed order, keeping correctness gates separate.
set -euo pipefail
[[ $# == 1 ]] || { echo "expected stream.jsonl.gz" >&2;exit 2; }
input=$(realpath -e "$1")
cd "$(dirname "$0")"
gzip -dc "$input"|jq -es 'length==471 and all(.[];.error==null)' >/dev/null || exit 1
speed=$({ gzip -dc ../mapped-promotion/native.jsonl.gz "$input" |sed -n '1,45p;472,516p'; } |
    jq -es --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq)
history=$(gzip -dc "$input" |sed -n '46,87p' |
    jq -es --slurpfile requests <(bash ../matrix-history/inputs.sh) -f ../matrix-history/check-history.jq |
    jq -e '{cases:length, scores:(map(.[2]*.[3])|add)}|select(.cases==42 and .scores==39482880)')
quality=$(gzip -dc "$input"|tail -n +88 |jq -es -f ../joint-prefill/picks.jq |
    jq -e --slurpfile a ../gb206-replay/first-questions.json --slurpfile b ../gb206-replay/second-questions.json \
        --slurpfile labels ../routed-batches/questions-tokens.json -f ../mapped-promotion/retention.jq)
jq -n --argjson speed "$speed" --argjson history "$history" --argjson quality "$quality" \
    '{history:$history,development:$quality,retains_all:($quality.lost_union==0),direct:$speed}'
