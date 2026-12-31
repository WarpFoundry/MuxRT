#!/usr/bin/env bash
set -euo pipefail
awk '
function reject() { failed=1; exit 1 }
{
    n=NR<=78?128:256
    l=int((NR-1)%78/2)
    if (NF!=7 || $1!=n || $2!=l || $3!=(NR-1)%2) reject()
    for(i=1;i<=7;i++) if($i!~/^[0-9]+$/) reject()
    if($4>8*n || $5<1 || $5>16 || $6>15*$4 || $7>$6 || ($5==1)!=($6==0)) reject()
    if(NR%2) first=$4
    else if(first+$4!=n*8) reject()
    active[n]+=$4
    changed[n]+=($5>1)
    moved[n]+=$6
    crossed[n]+=$7
}
END {
    if (failed || NR!=156) exit 1
    print "rows jobs varying_packs comparisons changed_positions changed_tiles"
    for(n=128;n<=256;n*=2)
        print n,active[n],changed[n],15*active[n],moved[n],crossed[n]
}' "${1:-placements.txt}"
