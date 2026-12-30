#!/usr/bin/env bash
# Recompute diagnostic results from archived one-token responses.
set -euo pipefail
cd "$(dirname "$0")"
for label in oldcold old newcold new newrepeat dev8cold dev8 sync8cold sync8;do
    profile=signed schedule=cycle
    if [[ $label == dev* || $label == sync* ]];then profile=development;fi
    if [[ $label == *cold ]];then schedule=blocks;fi
    if [[ $label == oldcold ]];then schedule=legacy;fi
    gzip -dc "$label.jsonl.gz" |
        jq -ces --arg profile "$profile" --arg schedule "$schedule" -f report.jq |
        jq -c --arg label "$label" '{($label):.}'
done | jq -es 'add'
for split in questions holdout;do
    jq -e --slurpfile first "first-$split.json" --slurpfile second "second-$split.json" \
        -f compare.jq "../routed-batches/$split-tokens.json"
done
