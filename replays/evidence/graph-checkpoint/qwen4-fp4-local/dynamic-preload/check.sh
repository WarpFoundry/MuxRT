#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -e --slurpfile base ../routed-batches/a16.json '
  .routing.preload_experts==true and del(.routing.preload_experts)==$base[0]' preload.json >/dev/null
cmp experts.json ../exact-products/experts.json
digest(){ awk -v path="$1/package/$2" '$2==path{print $1}' binaries.sha256; }
test -n "$(digest opt worker)"
test "$(digest off worker)" = "$(digest opt worker)"
test -n "$(digest base plugin.json)"
test "$(digest base plugin.json)" = "$(digest stage plugin.json)"
test "$(digest base plugin.json)" = "$(digest off plugin.json)"
test "$(digest opt plugin.json)" != "$(digest off plugin.json)"
for arm in base stage off opt;do
    for i in 1 2;do
        a="$arm$i"
        gzip -dc "$a.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$a.json"
        gzip -dc "$a.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq | cmp - "$a-pressure.json"
        gzip -dc "$a.jsonl.gz" | jq -es --rawfile csv <(gzip -dc "$a.csv.gz") -f ../request-pressure/clocks.jq | cmp - "$a-clocks.json"
    done
    echo "$arm"
    gzip -dc "$arm"{1,2}.jsonl.gz | jq -cs -f ../prefill-grid/median.jq
done
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="opt/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
