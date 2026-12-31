#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gzip -dc ../routed-activation/speed1.jsonl.gz |jq -cS 'del(.ms,.elapsed_ms)' >"$tmp/reference"
gzip -dc ../routed-activation/candidate.jsonl.gz |jq -cS 'del(.ms,.elapsed_ms)' >"$tmp/dev"
gzip -dc development.jsonl.gz |jq -cS 'del(.ms,.elapsed_ms)' |cmp - "$tmp/dev"
for path in speed1 w1 w2 base2; do
    gzip -dc "$path.jsonl.gz" |jq -cS 'del(.ms,.elapsed_ms)' |cmp - "$tmp/reference"
done
for run in speed1:w1 base2:w2; do
    gzip -dc "${run%:*}.jsonl.gz" "${run#*:}.jsonl.gz" |jq -es \
        --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq
done
jq -R 'split(" ")|map(tonumber)' trace16.txt |jq -es -f ../matrix-prefill/activity.jq
for width in 16 32; do
    gzip -dc "service$width.jsonl.gz" |jq -es \
        --slurpfile base <(gzip -dc ../routed-activation/service/first.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq
done
