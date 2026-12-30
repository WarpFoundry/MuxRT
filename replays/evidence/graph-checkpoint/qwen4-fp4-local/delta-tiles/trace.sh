#!/usr/bin/env bash
# Segment independent traces by measured prefill window.
set -euo pipefail
cd "$(dirname "$0")"
dir=../gb206-replay/device
jq -er '.samples|to_entries[]|select(.value.engine=="local-flare")|
    [(.key/3|floor),.value.round,.value.prompt_tokens,.value.device.first_activity_ns,
     .value.device.first_output_ns]|@tsv' "$dir/prefill.json" |
while read -r file round n start first;do
    printf -v file "%02d" "$file"
    xzcat "$dir/$file.tsv.xz" |
    awk -v a="$start" -v b="$first" -v n="$n" -v r="$round" '
      $1>=a && $2<=b && $5~/delta_prefill/ {
        if ($5~/PrologueKernel/) u++
        else if ($5~/PrepareKernel/) p++
        else if ($5~/RecurrenceKernel/) c++
        else exit 1
        ns+=$2-$1
      }
      END {printf "%d\t%d\t%d\t%d\t%d\t%.0f\n",r,n,u,p,c,ns}'
done
