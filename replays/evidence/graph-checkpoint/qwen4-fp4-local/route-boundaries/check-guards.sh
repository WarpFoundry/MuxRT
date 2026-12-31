#!/usr/bin/env bash
set -euo pipefail
awk '
BEGIN {
    fn[1]=223; fn[128]=439; fn[256]=316; fn[512]=67
}
{
    if (NF!=7) exit 1
    for (i=1;i<=7;i++) if ($i !~ /^(0|[1-9][0-9]*)$/) exit 1
    if ($1>=9 || !($2 in fn) || $3>1 || fn[$2]!=$4 || seen[$1,$2,$3]++ ||
        $5<1 || $5>128 || $5>8*$2 || $6!=8*2048*$2 || $7!=2048*$2) exit 1
    jobs+=$6
    sums+=$7
}
END {
    if (NR!=72 || jobs!=264536064 || sums!=33067008) exit 1
    print NR,"cases,",jobs,"job words,",sums,"sum words per comparison"
}' "${1:-$(dirname "$0")/guards.txt}"
