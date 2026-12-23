#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
validator=../../../../../extensions/hybrid-cuda/check-fragments.jq
for n in 0.8 2 4; do
    gzip -dc "$n.json.gz" | jq -e -f "$validator" |
        jq -e '.requests==16 and .changed==[]' >/dev/null
    gzip -dc "$n.json.gz" | jq -ec --arg size "$n" '
        if [.cases[]|[.length,.cap]]!=[[16,1],[33,7],[255,5],[256,15],[384,3],[512,8],[513,11],[543,13]]
        then error("wrong workloads") else . end |
        {size:$size,requests:(.pairs|length),
         prefill_steps:([.pairs[].trace[]|select(.phase=="prefill")]|length),
         shared_prefill_steps:([.pairs[].trace[]|select(.phase=="prefill" and .batch_width==2)]|length),
         decode_steps:([.pairs[].trace[]|select(.phase=="decode")]|length)}'
done
