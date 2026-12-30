#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in all standalone split final;do
    gzip -dc "$arm.jsonl.gz" | jq -es --slurpfile base <(gzip -dc ../packed-scale/grouped-trace.jsonl.gz) '
        def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        length==9 and output==($base|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' "$arm.tsv" | sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$arm.json"|tr '\t' ' '|sort -n)
done
for arm in base all standalone split final;do
    trace="$arm.tsv"
    if [[ $arm == base ]];then trace=../packed-scale/grouped-waves.tsv;fi
    awk -v a="$arm" '$2=="prefill" {
        t[$1]+=$5
        if ($3~/EncodingE2E/ && $3~/joint_tile/) j[$1]+=$5
        if ($3~/EncodingE2E/ && $3~/channel_tile/) c[$1]+=$5
    } END{for(n in t)printf "%s %d %.3f %.3f %.3f %.3f\n",a,n,c[n]/1e6,j[n]/1e6,(c[n]+j[n])/1e6,t[n]/1e6}' "$trace" | sort -k2n
done
test "$(awk '$2=="-"{print $1}' full.sha256)" = \
     "$(awk '$2=="a8.f32"{print $1}' ../vocabulary-rounding/rows.sha256)"
# Double-height standalone grids only appear on larger spans.
awk '$2=="prefill" && $3~/channel_tile.*EncodingE2ELj4ELj16E/{c[$1]+=$4}
     END{exit (c[16]!=0 || c[128]==0 || c[512]==0)}' final.tsv
