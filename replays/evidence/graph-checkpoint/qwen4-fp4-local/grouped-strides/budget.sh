#!/usr/bin/env bash
# Only for single compute stream profiles. With the raw worker trace,
# reject overlapping kernels before interpreting sums as elapsed time.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
arm=${1:?expected arm and optional absolute worker trace path}
jq -er '.[] | [.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,
    .device.busy_ns,.device.kernel_sum_ns,.device.idle_ns] | @tsv' "$arm.json" |
while read -r n begin end busy kernels idle; do
    if [[ $# == 2 ]]; then
        awk -v a="$begin" -v b="$end" '$1>=a && $1<b && $5!~/^@/{print $1,$2}' "$2" |
            sort -n | awk -v k="$kernels" '$1<last || $2<$1 {exit 1}
                {total+=$2-$1;last=$2} END{if(total!=k)exit 1}'
    fi
    awk -v n="$n" -v busy="$busy" -v k="$kernels" -v idle="$idle" -v span="$((end-begin))" '
        $1==n && $2=="prefill" {
            if ($3~/grouped_wave/) expert+=$5
            else if ($3~/(joint_tile|channel_tile)/) projection+=$5
            else other+=$5
        }
        END{
            if (expert+projection+other!=k || busy<k || busy+idle!=span) exit 1
            printf "%d %.3f %.3f %.3f %.3f %.3f %.3f\n",n,projection/1e6,expert/1e6,
                   other/1e6,(busy-k)/1e6,idle/1e6,span/1e6
        }' "$arm.tsv"
done
