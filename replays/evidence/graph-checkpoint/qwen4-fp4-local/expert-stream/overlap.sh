#!/usr/bin/env bash
# Intersect the expert H2D intervals with the union of kernel intervals.
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]] || { echo "expected DEVICE.json WORKER.tsv" >&2; exit 2; }
jq -er '.[]|[.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,
    .device.decode_span_ns,.device.kernel_sum_ns,.device.h2d.bytes]|@tsv' "$1" |
while read -r rows start output decode kernels bytes;do
    awk -v a="$start" -v b="$((output+decode))" '$1>=a && $2<=b' "$2" |
    sort -k1,1n -k2,2n |
    awk -v n="$rows" -v b="$output" -v kernels="$kernels" -v bytes="$bytes" '
    {
        if (NF!=5 || $2<$1 || ($1<b && $2>b)) exit 1
        if ($5=="@set") sets[$1<b ? "prefill" : "decode"]+=$2-$1
        if ($5!~/^@/) {
            if ($1<b) total+=$2-$1
            if (!k || $1>finish[k]) begin[++k]=$1
            if ($2>finish[k]) finish[k]=$2
        }
        if ($5=="@copy" && $4==1) {
            if ($1<b) sent+=$3
            if ($3==1769472) {start[++m]=$1;stop[m]=$2}
        }
    }
    END {
        if (total!=kernels || sent!=bytes) exit 1
        j=1
        for (i=1;i<=m;i++) {
            phase=start[i]<b ? "prefill" : "decode"
            count[phase]++
            elapsed[phase]+=stop[i]-start[i]
            while (j<=k && finish[j]<=start[i]) j++
            overlap=0
            for (l=j;l<=k && begin[l]<stop[i];l++) {
                left=begin[l]>start[i] ? begin[l] : start[i]
                right=finish[l]<stop[i] ? finish[l] : stop[i]
                overlap+=right-left
            }
            if (overlap>0) {active[phase]++;shared[phase]+=overlap}
        }
        for (p in count) printf "%d\t%s\t%d\t%d\t%.0f\t%.0f\t%.0f\n",n,p,count[p],active[p],elapsed[p],shared[p],sets[p]
    }' | sort
done
