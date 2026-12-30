#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../exact-products/experts.json
for arm in base resident mix cached; do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%s %d %d %.3f\n",arm,n,c[n],t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
    for run in 1 2; do
        gzip -dc "$arm$run.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$arm$run.json"
    done
    gzip -dc "$arm"{1,2}.jsonl.gz | jq -s -f ../prefill-grid/median.jq | cmp - "$arm-pooled.json"
done
for arm in base resident mix cached;do
    awk 'NF!=7 || $3<$4 || $4<0 || $5<$6 || $6<0 || (($4==0)!=($6==0)) {exit 1}
        END{if (NR!=6) exit 1}' "$arm-overlap.tsv"
    jq -r '.[] | [.prompt_tokens,.device.h2d.bytes,.device.h2d.sum_ns,.device.busy_ns,
        (.device.kernel_sum_ns+.device.h2d.sum_ns+.device.d2h.sum_ns)]|@tsv' "$arm-device.json" |
        awk 'NR==FNR {if ($2=="prefill") {bytes[$1]=$3*1769472;t[$1]=$5;covered[$1]=$6;sets[$1]=$7} next}
             !($1 in bytes) || bytes[$1]>$2 || t[$1]>$3 || covered[$1]!=($5+sets[$1]-$4) {exit 1}' "$arm-overlap.tsv" -
done
for run in 3 4; do
    gzip -dc "base$run.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
            --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "base$run.json"
done
gzip -dc base{3,4}.jsonl.gz | jq -s -f ../prefill-grid/median.jq | cmp - second-pooled.json
