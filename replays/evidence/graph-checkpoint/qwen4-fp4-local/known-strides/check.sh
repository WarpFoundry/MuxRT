#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
for run in fixed1 base1 base2 fixed2 base3 fixed3 fixed4 base4;do
    gzip -dc "$run.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq |
        cmp - "$run-pressure.json"
    if [[ $run == *[34] ]];then
        jq -e '.max_swap_mib==0' "$run-pressure.json" >/dev/null
    fi
    gzip -dc "$run.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../input-cache/inputs1.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json \
        -f ../routed-batches/timing.jq | cmp - "$run.json"
done
gzip -dc {base,fixed}{1,2}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - service.json
gzip -dc {base,fixed}{3,4}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - noswap.json
for arm in base fixed;do
    gzip -dc "$arm.jsonl.gz" |jq -es --slurpfile ref <(gzip -dc ../native-fp4/packaged.jsonl.gz) '
      def seq: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
      length==9 and seq==($ref|seq)' >/dev/null
    awk '$2=="prefill"{n[$1]+=$4;t[$1]+=$5}
         END{for(i in t)printf "%d %d %.0f\n",i,n[i],t[i]}' "$arm.tsv"|sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$arm.json"|tr '\t' ' '|sort -n)
    awk -v arm="$arm" '$2=="prefill" {
        total[$1]+=$5
        if ($3~/joint_tile|channel_tile/) {
            if ($3~/EncodingE2E/) mx[$1]+=$5
            if ($3~/EncodingE0E/) bf[$1]+=$5
        }
    } END{for(n in total)printf "%s %s %.3f %.3f %.3f\n",arm,n,mx[n]/1e6,bf[n]/1e6,total[n]/1e6}' "$arm.tsv" |sort -k2n
done
cmp answers.json ../input-cache/answers.json
cmp full.sha256 ../input-cache/full.sha256
cmp verified.txt ../input-cache/verified.txt
jq -e --slurpfile ref ../input-cache/resume.json --arg worker "$(awk '$2=="fixed/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    .model==$ref[0].model' resume.json >/dev/null
