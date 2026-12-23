#!/usr/bin/env bash
# Print Markdown rows for the timing tables, using matched rounds.
set -euo pipefail
[[ $# -le 2 ]] || exit 2
if [[ $# -eq 2 ]]; then set -- "$1" "$(realpath -e "$2")"; fi
cd "$(dirname "$(realpath -e "$0")")"
case ${1:-questions} in
    questions) small=paired ;;
    holdout) small=holdout ;;
    *) exit 2 ;;
esac
# Optional model directory for a separate replay, e.g. /path/to/run/4.
sizes=(0.8 2 4)
if [[ $# -eq 2 ]]; then
    sizes=("$(basename "$2")")
    [[ ${sizes[0]} =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2
fi
for n in "${sizes[@]}"; do
    if [[ $# -eq 2 ]]; then
        file=$2/$1/comparison.json
    elif [[ $n == 0.8 ]]; then
        file=../dual-panel-5ea78f6a/bundle/$small/report.json
    else
        file=$n/${1:-questions}/comparison.json
    fi
    jq -er '
        (.pt2,.onnx) |
        if has("runs") then .runs[][]
        else . as $p | range(2) as $r | range(3) as $i |
            {local:$p.local.timings[$r][$i],peer:$p.peer.timings[$r][$i]} |
            .tokens=.local.tokens
        end |
        [.tokens,.peer.first_ms,.local.first_ms,.peer.decode15_ms,.local.decode15_ms] | @tsv
    ' "$file" | LC_ALL=C awk -v n="$n" '
    function add(t,i,v) {
        if (count[t]==1 || v<lo[t,i]) lo[t,i]=v
        if (count[t]==1 || v>hi[t,i]) hi[t,i]=v
    }
    function span(t,i,fmt, a,b) {
        a=sprintf(fmt,lo[t,i])
        b=sprintf(fmt,hi[t,i])
        if (a==b) return a
        if (a ~ /^-/ && b ~ /^[+]/) return a " … " b
        if (a ~ /^[+]/) sub(/^[+]/,"",b)
        return a "–" b
    }
    {
        count[$1]++
        for(i=2;i<=5;i++) add($1,i,$i)
        add($1,6,15000/$4)
        add($1,7,15000/$5)
        add($1,8,100*($4/$5-1))
        add($1,9,$2-$3)
        ok+=($3<=$2)+($5<=$4)
    }
    END {
        if (NR!=12 || count[16]!=4 || count[128]!=4 || count[512]!=4) exit 2
        printf "| %sB | %s | %s | %s | %s | %s%% | %s | %d/24 |\n",n,span(512,2,"%.2f"),span(512,3,"%.2f"),span(512,6,"%.1f"),span(512,7,"%.1f"),span(512,8,"%+.1f"),span(512,9,"%+.2f"),ok
        for(t=16;t<=512;t*=t==16?8:4)
            printf "| %sB | %d | %s | %s | %s | %s |\n",n,t,span(t,2,"%.2f"),span(t,3,"%.2f"),span(t,4,"%.2f"),span(t,5,"%.2f")
    }'
done
