#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
for run in wave1 base1 base2 wave2 base3 wave3 wave4 base4;do
    gzip -dc "$run.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq |
        cmp - "$run-pressure.json"
    jq -e '.max_swap_mib==0' "$run-pressure.json" >/dev/null
    gzip -dc "$run.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../known-strides/fixed3.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json \
        -f ../routed-batches/timing.jq | cmp - "$run.json"
done
gzip -dc {base,wave}{1,2}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - service.json
gzip -dc {base,wave}{3,4}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - reverse.json
for arm in initial large base wave;do
    gzip -dc "$arm.jsonl.gz" |jq -es --slurpfile ref <(gzip -dc ../native-fp4/packaged.jsonl.gz) '
      def seq: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
      length==9 and seq==($ref|seq)' >/dev/null
    awk '$2=="prefill"{n[$1]+=$4;t[$1]+=$5}
         END{for(i in t)printf "%d %d %.0f\n",i,n[i],t[i]}' "$arm.tsv"|sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$arm.json"|tr '\t' ' '|sort -n)
    awk -v arm="$arm" '$2=="prefill" {
        total[$1]+=$5
        if ($3~/grouped_wave/) {
            if ($3~/waveILb0E/) up[$1]+=$5
            if ($3~/waveILb1E/) down[$1]+=$5
        }
    } END{for(n in total)printf "%s %s %.3f %.3f %.3f\n",arm,n,up[n]/1e6,down[n]/1e6,total[n]/1e6}' "$arm.tsv" |sort -k2n
done
for arm in base wave;do
    bash budget.sh "$arm" | cmp - "$arm-budget.txt"
    jq -e '.exit_code==0 and .signal==null and .duration_us>0' "$arm-exit.json" >/dev/null
    awk '$2=="decode"{print $1,$3,$4}' "$arm.tsv" | sort | cmp - <(awk '$2=="decode"{print $1,$3,$4}' initial.tsv | sort)
done
cmp answers.json ../known-strides/answers.json
cmp full.sha256 ../known-strides/full.sha256
cmp verified.txt ../known-strides/verified.txt
jq -e --slurpfile ref ../known-strides/resume.json --arg worker "$(awk '$2=="wave/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    .model==$ref[0].model' resume.json >/dev/null
