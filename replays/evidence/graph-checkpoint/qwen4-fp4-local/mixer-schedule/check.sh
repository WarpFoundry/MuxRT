#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gzip -dc ../routed-activation/speed1.jsonl.gz |jq -cS 'del(.ms,.elapsed_ms)' >"$tmp/ref"
for path in opt1 control1 control2 opt2 integrated; do
    gzip -dc "$path.jsonl.gz" |jq -cS 'del(.ms,.elapsed_ms)' |cmp - "$tmp/ref"
done
for i in 1 2; do
    gzip -dc "control$i.jsonl.gz" "opt$i.jsonl.gz" |jq -es \
        --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq
done
gzip -dc service.jsonl.gz |jq -es \
    --slurpfile base <(gzip -dc ../sequence-schedule/service.jsonl.gz) \
    --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq
