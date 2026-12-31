#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/service"
cmp <(head -2 binaries.sha256) <(head -2 ../../pinned-preload/service/binaries.sha256)
test "$(awk '/plugin.json$/{print $1}' binaries.sha256)" = "$(awk '/plugin.json$/{print $1}' ../../joint-tiles/inputs.sha256)"
for name in first second;do
    gzip -dc "$name.jsonl.gz" |jq -c '.result.ids'|cmp - <(gzip -dc ../speed1.jsonl.gz|jq -c '.token_ids')
    gzip -dc "$name.jsonl.gz" |jq -es --slurpfile base <(gzip -dc first.jsonl.gz) \
        --slurpfile panel ../../../hyperflare-baseline/samples.json \
        -f ../../routed-batches/timing.jq |cmp - "$name.json"
    gzip -dc "$name.jsonl.gz" |jq -es -f ../../request-pressure/pressure.jq |cmp - "$name-pressure.json"
done
gzip -dc ../../pinned-preload/service/pin{1,2}.jsonl.gz first.jsonl.gz second.jsonl.gz |jq -es -f ../../packed-scale/service.jq |cmp - paired.json
gzip -dc ../../pinned-preload/service/pin1.jsonl.gz first.jsonl.gz |jq -es -f sequences.jq |cmp - sequences.json
