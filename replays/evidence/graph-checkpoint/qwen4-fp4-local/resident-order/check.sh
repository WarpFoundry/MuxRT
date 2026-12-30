#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../exact-products/experts.json
for arm in base ready mix; do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '$2=="prefill" && $3~/grouped_wave|project_wave/{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%s %d %d %.3f\n",arm,n,c[n],t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
    runs=2
    if [[ $arm == base ]]; then runs=4; fi
    for ((run=1;run<=runs;++run)); do
        gzip -dc "$arm$run.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$arm$run.json"
    done
done
for arm in base ready mix; do
    awk '$2=="prefill"{t[$1]+=$5} END{for(n in t) printf "%d %.0f\n",n,t[n]}' "$arm-gaps.tsv" |
        sort -n | cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.idle_ns)"' "$arm-device.json")
done
for candidate in ready mix; do
cmp <(jq 'map([.prompt_tokens,.device.h2d.bytes,.device.h2d.count])' base-device.json) \
    <(jq 'map([.prompt_tokens,.device.h2d.bytes,.device.h2d.count])' "$candidate-device.json")
cmp <(awk '$3=="before_expert_upload"{print $1,$2,$4}' base-gaps.tsv) \
    <(awk '$3=="before_expert_upload"{print $1,$2,$4}' "$candidate-gaps.tsv")
done
