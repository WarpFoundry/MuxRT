#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in base1 test1 test2 base2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../grouped.jsonl.gz) \
          --slurpfile panel ../../../hyperflare-baseline/samples.json -f ../timing.jq |
        cmp - "$arm.json"
done
