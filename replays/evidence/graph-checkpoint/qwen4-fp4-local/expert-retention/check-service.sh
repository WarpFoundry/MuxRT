#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/service"
for name in base1 candidate1 candidate2 base2;do
    gzip -dc "$name.jsonl.gz" |jq -es \
        --slurpfile base <(gzip -dc ../../input-cache/inputs1.jsonl.gz) \
        --slurpfile panel ../../../hyperflare-baseline/samples.json \
        -f ../../routed-batches/timing.jq |cmp - "$name.json"
    gzip -dc "$name.jsonl.gz"|jq -es -f ../../request-pressure/pressure.jq |cmp - "$name-pressure.json"
done
gzip -dc {base,candidate}{1,2}.jsonl.gz |jq -es -f ../../packed-scale/service.jq |cmp - paired.json
