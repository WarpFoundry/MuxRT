#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in copy move direct;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
    gzip -dc "$arm.jsonl.gz" |
        jq -es --rawfile raw "$arm.txt" -f summary.jq |
        jq -c '.[]' | cmp - "$arm-counts.jsonl"
done
# Same sequence of first loads and restores on every forward.
cmp <(cut -d' ' -f1-4 copy.txt) <(cut -d' ' -f1-4 move.txt)
cmp <(cut -d" " -f1-4 copy.txt) <(cut -d" " -f1-4 direct.txt)
for arm in copy move direct;do
    jq -cs '
        def sum($key): map(.[$key])|add;
        map(select(.warmup==false))|group_by(.tokens)[]|
        .[0].tokens as $n | ["prefill","decode"][] as $phase |
        map(.[$phase]) |
        {n:$n,phase:$phase,reads:sum("reads"),restores:sum("restores"),
        read_ms:(sum("read_ns")/1e6),insert_ms:(sum("insert_ns")/1e6),
        restore_ms:(sum("restore_ns")/1e6)}' "$arm-counts.jsonl"
done
