#!/usr/bin/env bash
# Sum uncovered GPU time before the next observed operation.
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]]
jq -er '.[]|[.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,.device.idle_ns]|@tsv' "$1" |
while read -r tokens first last idle;do
    awk -v a="$first" -v b="$last" '$1>=a && $2<=b' "$2" |
        sort -k1,1n -k2,2n |
        awk -v a="$first" -v b="$last" -v idle="$idle" -v tokens="$tokens" '
        BEGIN {end=a}
        {
            if ($1>end) {
                gap=$1-end
                kind=$5=="@copy" ? $4 ":" $3 : ($5=="@set" ? "set" : "kernel")
                sum[kind]+=gap
                count[kind]++
                if (gap>peak[kind]) peak[kind]=gap
                total+=gap
            }
            if ($2>end) end=$2
        }
        END {
            if (total!=idle || end!=b || NR==0) exit 1
            for (k in sum) printf "%d\t%s\t%d\t%.0f\t%.0f\n",tokens,k,count[k],sum[k],peak[k]
        }' | sort -k4,4nr
done
