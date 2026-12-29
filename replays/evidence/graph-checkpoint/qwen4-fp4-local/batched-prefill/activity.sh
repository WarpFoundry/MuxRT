#!/usr/bin/env bash
# Input is the raw worker TSV. Report gaps by the following activity.
set -euo pipefail
export LC_ALL=C
[[ $# -le 1 ]] || { echo "expected optional device report" >&2; exit 2; }
report=${1:-$(dirname "$0")/device.json}
read -r start end < <(jq -r '.[2].device|[.first_activity_ns,.first_output_ns]|@tsv' "$report")
awk -F'\t' -v lo="$start" -v hi="$end" '
    $1>=lo && $2<=hi {print $1,$2,($5=="@copy" ? $4 ":" $3 : $5)}' |
sort -k1,1n -k2,2n |
awk 'last && $1>last {sum[$3]+=$1-last; n[$3]++}
    $2>last {last=$2}
    END{for(i in n)printf "%.0f\t%d\t%s\n",sum[i],n[i],i}' |
sort -rn
