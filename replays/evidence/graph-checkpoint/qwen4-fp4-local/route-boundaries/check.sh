#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then set -- first.txt second.txt; fi
awk '
function reject() { print "Invalid record", FILENAME, FNR > "/dev/stderr"; bad=1; exit 1 }
FNR==1 { if (previous && previous!=108) reject(); files++ }
{
    previous=FNR
    k=(FNR-1)%36
    if (NF!=11 || $1!=int(k/4) || $2!=(k%4<2?128:256) || $3!=k%2) reject()
    for (i=1;i<=11;i++) if ($i !~ /^[0-9]+$/) reject()
    if ($4>16 || $5>8*$2*$4 || $6>$4 || $7>$6 || $10!=$6 || $11>$10 ||
        $8<$6 || $8>2048*$5 || (!$6 && $8) ||
        $9<$7 || $9>2048*$2*$7 || ($2==128 && $4)) reject()
    for (i=4;i<=11;i++) total[$2,i]+=$i
    if ($11) layers[$2,$1]=1
    if ($2==256) hits+=$11
    if (FNR%36==0) { if (!hits) reject(); hits=0 }
}
END {
    if (bad || previous!=108 || NR!=108*files) exit 1
    print "rows comparisons orders cross job_runs sum_runs job_words sum_words swaps swap_sums layers"
    for (n=128;n<=256;n*=2) {
        printf "%d %d",n,files*864
        for (i=4;i<=11;i++) printf " %d",total[n,i]
        for (l=0;l<9;l++) if (layers[n,l]) printf " %d",l
        print ""
    }
}' "$@"
