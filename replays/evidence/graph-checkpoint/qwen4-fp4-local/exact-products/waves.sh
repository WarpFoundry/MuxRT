#!/usr/bin/env bash
# Count projection calls and elapsed GPU time for both measured phases.
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]] || { echo 'expected DEVICE.json WORKER.tsv' >&2; exit 2; }
jq -er '.[]|[.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,
    .device.decode_span_ns,.device.kernels,.device.kernel_sum_ns]|@tsv' "$1" |
while read -r n first out decode calls elapsed;do
    awk -v a="$first" -v b="$out" -v end="$((out+decode))" -v n="$n" -v calls="$calls" -v elapsed="$elapsed" '
        $1>=a && $2<=end && $5 !~ /^@/ {
            if ($2<$1 || NF!=5 || ($1<b && $2>b)) exit 1
            phase=$1<b ? "prefill" : "decode"
            if ($1<b) {total+=$2-$1;seen++}
            key=phase"\t"$5
            count[key]++
            sum[key]+=$2-$1
        }
        END {
            if (total!=elapsed || seen!=calls) exit 1
            for (k in sum) printf "%d\t%s\t%d\t%.0f\n",n,k,count[k],sum[k]
        }' "$2" | sort
done
