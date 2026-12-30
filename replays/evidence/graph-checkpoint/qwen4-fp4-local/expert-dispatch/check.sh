#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../exact-products/experts.json
for arm in base dual scale align guard; do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%s %d %d %.3f\n",arm,n,c[n],t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
    awk -v arm="$arm" '$3~/grouped_wave|project_wave|activate_wave|swiglu/{
        c[$1,$2]+=$4;t[$1,$2]+=$5
    } END{for(k in t){split(k,a,SUBSEP);printf "%s %s %d %d %.3f\n",arm,a[2],a[1],c[k],t[k]/1e6}}' \
        "$arm-waves.tsv" | sort -k2,2 -k3n
done
for arm in base guard; do
    for run in 1 2; do
        gzip -dc "$arm$run.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$arm$run.json"
    done
    gzip -dc "$arm"{1,2}.jsonl.gz | jq -s -f ../prefill-grid/median.jq | cmp - "$arm-pooled.json"
done
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="guard/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
