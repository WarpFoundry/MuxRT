#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for size in small large; do
    bash compare.sh "$size" | diff - "$size/medians.json"
    if [[ $size == small ]]; then
        jq -cs '[.[].samples[]|[.id,.local,.local_logprob]]' ../dual-panel-5ea78f6a/bundle/{paired,holdout}/pt2/quality.json
    else
        gzip -dc ../fresh-panels-5ea78f6a/4/{questions,holdout}/pt2.json.gz |
            jq -cs '[.[].rows[]|[.id,.token,.score]]'
    fi | cmp - <(gzip -dc "$size/scores.json.gz")
    gzip -dc "$size/fragments.gz" | jq -e -f ../../../../../extensions/hybrid-cuda/check-fragments.jq |
        jq -e '.requests==16 and .changed==[]' >/dev/null
    echo "$size matched both panels"
done
