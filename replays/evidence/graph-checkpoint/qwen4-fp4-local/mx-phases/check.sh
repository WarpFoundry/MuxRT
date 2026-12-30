#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash trace.sh | cmp - trace.tsv
test "$(wc -l <trace.tsv)" = 60
gzip -dc results.jsonl.gz | jq -es \
    --slurpfile refs <(gzip -dc ../{gb206-replay,scattered-reads}/{pairs,device}/jsonl.gz | jq -c 'select(.engine=="local-flare" and .warmup==false)') \
    --slurpfile control <(gzip -dc ../input-cache/inputs1.jsonl.gz) \
    -f report.jq | cmp - report.json
cmp verified.txt ../input-cache/verified.txt
gzip -dc results.jsonl.gz | jq -es \
    --slurpfile refs <(gzip -dc ../{gb206-replay,scattered-reads}/{pairs,device}/jsonl.gz | jq -c 'select(.engine=="local-flare" and .warmup==false)') \
    -f history.jq | cmp - history.json
