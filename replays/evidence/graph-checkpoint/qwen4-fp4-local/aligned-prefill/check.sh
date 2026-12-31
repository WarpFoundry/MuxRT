#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cmp verified.txt ../joint-prefill/verified.txt
for name in stream control; do
    gzip -dc "$name.jsonl.gz" >"$tmp/results"
    jq -es -f measure.jq "$tmp/results" | cmp - "$name.json"
    tail -n384 "$tmp/results" | jq -es -f ../joint-prefill/picks.jq >"$tmp/$name.picks"
    jq -e --slurpfile plan ../input-cache/inputs.json '
        .sealed and .peak_mib==$plan[0].allocation.device_mib and
        .high_water_bytes<=.pool_limit_bytes and .pool_limit_bytes<=.peak_mib*1048576' "$name.pool" >/dev/null
done
jq '.rows|map(.[3])' ../routed-batches/questions-tokens.json | cmp - "$tmp/control.picks"
jq -n --slurpfile picks "$tmp/stream.picks" --slurpfile labels ../routed-batches/questions-tokens.json '
    [range(384) as $i | [$labels[0].rows[$i][0],$picks[0][$i]]]' |
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile test /dev/stdin -f ../delta-tiles/panel.jq |cmp - panel.json
jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
    --slurpfile lengths ../matrix-routes/lengths.json \
    --slurpfile trial <(gzip -dc stream.jsonl.gz) \
    --slurpfile control <(gzip -dc control.jsonl.gz) -f compare.jq |cmp - comparison.json
