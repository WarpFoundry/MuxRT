#!/usr/bin/env bash
# Compare the same measured requests and promotion counts across builds.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
printf 'build\tround\ttokens\tdevice_ns\texchanges\td2h_ns\tmapped_ns\th2d_slots\n'
for build in ../fanout-pairs/full trial;do
    dir="$build/device"
    jq -er '.samples|to_entries[]|select(.value.engine=="muxrt")|
        [(.key/3|floor),.value.round,.value.prompt_tokens,.value.device.first_activity_ns,
         .value.device.first_output_ns]|@tsv' "$dir/prefill.json" |
    while read -r i r n a b;do
        xzcat "$dir/0$i.tsv.xz" |awk -v a="$a" -v b="$b" -v r="$r" -v n="$n" -v build="$build" '
        $1>=a && $2<=b {
            if ($5=="@copy" && $3==1769472) {
                if ($4==1) up++
                if ($4==2) {down++;read_ns+=$2-$1}
            }
            if ($5~/exchange_vectors/) {mapped++;swap_ns+=$2-$1}
        }
        END {
            if (build=="trial"?down:mapped) exit 1
            printf "%s\t%d\t%d\t%.0f\t%d\t%.0f\t%.0f\t%d\n",build,r,n,b-a,down+mapped,read_ns,swap_ns,up
        }'
    done
done
