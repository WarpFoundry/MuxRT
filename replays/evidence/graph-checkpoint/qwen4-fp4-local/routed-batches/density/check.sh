#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in wide1 base1 base2 wide2 origin1 adapt1 adapt2 origin2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../grouped.jsonl.gz) \
          --slurpfile panel ../../../hyperflare-baseline/samples.json -f ../timing.jq |
        cmp - "$arm.json"
done
for arm in base wide;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../grouped.jsonl.gz) '
          def results: map([.sample,.prompt,.result.ids,.result.token_logprobs]);
          length==9 and results==($base[:9]|results)' >/dev/null
    awk '{count[$1]+=$2;sum[$1]+=$3} END{for(n in count) printf "%d %d %.0f\n",n,count[n],sum[n]}' \
        "$arm-kernels.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
done
