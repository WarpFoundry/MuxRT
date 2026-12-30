#!/usr/bin/env bash
# Qwen4 single-request CUPTI replay. Labels describe adjacency only.
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]] || { echo 'expected DEVICE.json WORKER.tsv' >&2; exit 2; }
jq -er '.[]|[.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,
    .device.decode_span_ns,.device.idle_ns]|@tsv' "$1" |
while read -r rows start output decode idle;do
    awk -v a="$start" -v b="$((output+decode))" '$1>=a && $2<=b' "$2" |
    sort -k1,1n -k2,2n |
    awk -v n="$rows" -v a="$start" -v b="$output" -v end="$((output+decode))" -v idle="$idle" '
    BEGIN {cursor=a}
    {
        if (NF!=5 || $2<$1 || ($1<b && $2>b)) exit 1
        phase=$1<b ? "prefill" : "decode"
        gap=$1>cursor ? $1-cursor : 0
        if (phase=="prefill") pre+=gap
        label="other"
        if (prev=="route") {
            if ($5!~/mx_activation/) exit 1
            label="after_route"
        } else if ($5=="@copy" && $4==1 && $3==1769472) label="before_expert_upload"
        else if (prev=="expert") label="after_expert_upload"
        else if ($5=="@copy" && $4==1) label="before_other_upload"
        else if ($5=="@copy" && $4==2) label="before_download"
        key=phase"\t"label
        calls[key]++
        lost[key]+=gap
        if (gap>peak[key]) peak[key]=gap
        prev=""
        if ($5=="@copy" && $4==2 && ($3==36 || $3==36*n)) {
            if (last!~/rank_rows/) exit 1
            prev="route"
        }
        if ($5=="@copy" && $4==1 && $3==1769472) prev="expert"
        last=$5
        if ($2>cursor) cursor=$2
    }
    END {
        if (pre!=idle || cursor!=end || calls["prefill\tafter_route"]!=40 ||
            calls["decode\tafter_route"]!=600) exit 1
        for (k in calls) printf "%d\t%s\t%d\t%.0f\t%.0f\n",n,k,calls[k],lost[k],peak[k]
    }' | sort
done
