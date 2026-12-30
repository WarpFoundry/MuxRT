#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in base1 async1 async2 base2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
for arm in base async;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc base1.jsonl.gz) '
          def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
          length==9 and results==($base[:9]|results)' >/dev/null
    jq -er '.[]|[.prompt_tokens,.device.idle_ns]|@tsv' "$arm-device.json" |
        cmp - <(awk '$2=="prefill"{time[$1]+=$5} END{for(n in time) printf "%d\t%.0f\n",n,time[n]}' "$arm-gaps.tsv"|sort -n)
    awk '$3=="after_route" {
        if ($4!=($2=="prefill" ? 40 : 600) || $6>$5) exit 1
        count++
    } END {if(count!=6) exit 1}' "$arm-gaps.tsv"
done
