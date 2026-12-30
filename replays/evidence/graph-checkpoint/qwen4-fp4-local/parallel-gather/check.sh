#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for run in base1 pool1 pool2 base2;do
    gzip -dc "$run.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq |
        cmp - "$run-pressure.json"
    gzip -dc "$run.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../native-fp4/service.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json \
        -f ../routed-batches/timing.jq | cmp - "$run.json"
done
gzip -dc {base,pool}{1,2}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - service.json
