#!/usr/bin/env bash
# Cross-check the static call counts against both sets of independent
# reference traces. The trace records symbols, not argument pointers.
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
for capture in . ../scattered-reads; do
    dir="$capture/device"
    jq -er '.samples|to_entries[]|select(.value.engine=="local-flare")|
        [(.key/3|floor),.value.round,.value.prompt_tokens,.value.device.first_activity_ns,
         .value.device.first_output_ns,.value.device.decode_span_ns]|@tsv' "$dir/prefill.json" |
    while read -r file round n start first decode; do
        printf -v file "%02d" "$file"
        xzcat "$dir/$file.tsv.xz" |
        awk -v a="$start" -v b="$first" -v span="$decode" -v n="$n" -v r="$round" -v dir="$capture" '
            $1>=a && $2<=b+span {
                if ($5~/A4PackedQuantize|A4PackedPrefillGemm/) bad=1
                if ($5~/tiered_moe_gather_kernel/) k=1
                else if ($5~/W4A16FusedMoeKernel/) k=2
                else if ($5~/W4A16TopKSumKernel/) k=3
                else next
                if ($2<$1 || ($1<b && $2>b)) bad=1
                p=($1>=b)
                count[p,k]++
                ns[p,k]+=$2-$1
            }
            END {
                for(p=0;p<=1;p++) {
                    for(k=1;k<=3;k++) if(count[p,k]!=(p?600:79)) bad=1
                    if(bad) exit 1
                    printf "%s\t%d\t%d\t%s\t%d\t%.0f\t%.0f\t%.0f\n",dir,r,n,p?"decode":"prefill",count[p,2],ns[p,1],ns[p,2],ns[p,3]
                }
            }'
    done
done
