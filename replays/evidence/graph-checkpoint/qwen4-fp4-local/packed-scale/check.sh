#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../exact-products/experts.json
for arm in base candidate grouped;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$arm-device.json"|tr '\t' ' '|sort -n)
    awk -v a="$arm" '$2=="prefill"{t[$1]+=$5;if($3~/project_wave|grouped_wave|swiglu/) e[$1]+=$5}
        END{for(n in t)printf "%s %d %.3f %.3f\n",a,n,e[n]/1e6,t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
done
for arm in base{1..4} candidate{1,2} grouped{1,2};do
    gzip -dc "$arm.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq | cmp - "$arm-pressure.json"
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
            --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
gzip -dc {base,candidate}{1,2}.jsonl.gz | jq -es -f service.jq | cmp - service.json
gzip -dc base{3,4}.jsonl.gz grouped{1,2}.jsonl.gz | jq -es -f service.jq | cmp - grouped.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="grouped/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
done
