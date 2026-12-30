#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in h1 b1 b2 h2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../grouped.jsonl.gz) \
          --slurpfile panel ../../../hyperflare-baseline/samples.json -f ../timing.jq |
        cmp - "$arm.json"
done
awk '{sum[$1]+=$4} END {for (n in sum) printf "%d %.0f\n",n,sum[n]}' gaps.tsv |
    sort -n | cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.idle_ns)"' device.json)
