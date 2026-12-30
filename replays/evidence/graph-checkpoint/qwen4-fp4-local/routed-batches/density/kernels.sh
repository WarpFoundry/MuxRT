#!/usr/bin/env bash
# Sum CUDA kernels wholly contained in each measured prefill window.
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]]
jq -er '.[]|[.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,.device.kernels,.device.kernel_sum_ns]|@tsv' "$1" |
while read -r n first last calls elapsed;do
    awk -v a="$first" -v b="$last" -v n="$n" -v calls="$calls" -v elapsed="$elapsed" '
        $1>=a && $2<=b && $5 !~ /^@/ {
            key=$5
            if ($2<$1 || NF!=5) exit 1
            count[key]++
            sum[key]+=$2-$1
            total+=$2-$1
            seen++
        }
        END {
            if (total!=elapsed || seen!=calls) exit 1
            for (k in sum) printf "%d\t%d\t%.0f\t%s\n",n,count[k],sum[k],k
        }' "$2" | sort -k3,3nr
done
