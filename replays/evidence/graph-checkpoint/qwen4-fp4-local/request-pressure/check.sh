#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq 'del(.routing.fixed_order)' ../routed-batches/a16.json | cmp - id.json
digest(){ awk -v path="$1/package/$2" '$2==path{print $1}' binaries.sha256; }
test -n "$(digest lazy worker)"
test -n "$(digest lazy plugin.json)"
test "$(digest lazy worker)" = "$(digest base worker)"
test "$(digest lazy plugin.json)" = "$(digest eager plugin.json)"
for arm in normal noswap lazy eager;do
    for i in 1 2;do
        a="$arm$i"
        gzip -dc "$a.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$a.json"
        gzip -dc "$a.jsonl.gz" | jq -es -f pressure.jq | cmp - "$a-pressure.json"
        gzip -dc "$a.jsonl.gz" | jq -es --rawfile csv <(gzip -dc "$a.csv.gz") -f clocks.jq | cmp - "$a-clocks.json"
    done
    echo "$arm"
    gzip -dc "$arm"{1,2}.jsonl.gz | jq -cs -f ../prefill-grid/median.jq
done
