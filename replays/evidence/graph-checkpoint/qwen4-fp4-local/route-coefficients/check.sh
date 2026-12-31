#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
git -C ../../../../.. archive 4698048aef2638b8a3098316f599d1a4f6de000c extensions/mixed-moe |
    tar -x -C "$tmp"
(cd "$tmp/extensions/mixed-moe"; sha256sum -c "$OLDPWD/sources.sha256")
cd service
for name in base1 candidate1 candidate2 base2; do
    gzip -dc "$name.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../../input-cache/inputs1.jsonl.gz) \
        --slurpfile panel ../../../hyperflare-baseline/samples.json \
        -f ../../routed-batches/timing.jq >"$tmp/$name.json"
    gzip -dc "$name.jsonl.gz" | jq -es -f ../../request-pressure/pressure.jq >"$tmp/$name-pressure.json"
done
gzip -dc {base,candidate}{1,2}.jsonl.gz | jq -es -f ../../packed-scale/service.jq >"$tmp/paired.json"
for report in "$tmp"/*.json; do cmp "$report" "$(basename "$report")"; done
cat paired.json
