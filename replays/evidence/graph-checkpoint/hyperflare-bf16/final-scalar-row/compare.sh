#!/usr/bin/env bash
set -euo pipefail
cd "${1:?measurement directory}"
gzip -dc {before1,after1,after2,before2}.json.gz | jq -es '
    def med: sort | (.[7]+.[8])/2000000;
    if length!=4 or (map(map(.ns))|unique|length)!=4 or any(.[]; length!=230) or
       (map(map([.length,.token,.score]))|unique|length)!=1 or
       any(.[][]; (.token|type!="number" or .<0 or .!=floor) or (.ns|type!="number" or .<=0) or (.score|type!="number" or isfinite==false or .>0)) or
       any(.[]; map(.length) != ([range(10)|[17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,63,127,128,129,255,271,511,512][]]))
    then error("different output or incomplete measurements") else . end |
    . as [$a,$b,$c,$d] |
    [[$a,$b],[$d,$c]] | map(transpose[46:][]) |
    group_by(.[0].length) | map({
        tokens:.[0][0].length,baseline_ms:(map(.[0].ns)|med),candidate_ms:(map(.[1].ns)|med),
        change_ms:(map(.[1].ns-.[0].ns)|med),
        faster:map(select(.[1].ns<.[0].ns))|length})'
