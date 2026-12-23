#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for n in 0.8 2 4;do
    bash ../../import-replay/verify.sh "$n"
    gzip -dc "../../import-replay/$n.jsonl.gz" | sha256sum | sed "s/  -$/  $n.check/" | grep -Fxf - direct.sha256 >/dev/null
    for mode in base deploy; do
        name=$mode$n
        jq -ces --arg name "$name" '
            def median: sort | (.[3]+.[4])/2000000;
            .[0] as $x | .[1].first as $ref |
            (.[2] | map(select(.name==$name))) as $mem |
            if ($x|length)!=30 or ($mem|length)!=1 or $mem[0].samples<=0 or
               $mem[0].peak_mib<=0 or
               ([$x[]|[.ids,.token_logprobs]]!=[$ref[]|[.ids,.token_logprobs]]) or
               any($x[]; (.arrival_ns|length)!=16 or (.arrival_ns|sort)!=.arrival_ns)
            then error($name+" incomplete or changed")
            else $mem[0]+{ms:[range(3) as $j |
                [range(6+$j;30;3) as $i|$x[$i].arrival_ns] |
                [(map(.[0])|median),(map(.[15]-.[0])|median)]]}
            end' "$name.json" "../resident-views/local$n.json" memory.json
    done
done
