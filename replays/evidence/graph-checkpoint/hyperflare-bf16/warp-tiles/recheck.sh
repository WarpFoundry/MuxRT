#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for n in 0.8 2 4; do
    gzip -dc "$n.json.gz" | jq -ces --arg size "$n" '
        def valid:
            length==160 and all(to_entries[];
              .value.length==(128+(.key/10|floor)) and .value.warmup==(.key%10<2) and
              (.value.response | (.ids|length)==1 and (.token_logprobs|length)==1 and
               (.arrival_ns|length)==1 and (.arrival_ns[0]|type=="number" and .>0)));
        def times:
            map(select(.warmup|not)) | group_by(.length) |
            map(map(.response.arrival_ns[0]) | sort | (.[3]+.[4])/2000000);
        if length!=4 or (all(.[];valid)|not) or
           (map(map(del(.response.arrival_ns)))|unique|length)!=1
        then error("incomplete trial or different output") end |
        map(times) | [.[0],.[3]] as $old | [.[1],.[2]] as $new |
        {size:$size,old:$old,new:$new,
         changes:[range(6;16) as $i |
            {length:128+$i,percent:((($new[0][$i]+$new[1][$i])/($old[0][$i]+$old[1][$i])-1)*100)}]}
    '
done
for n in 0.8 2 4; do
    jq -es 'map([.rows, (.first,.repeat|map(del(.arrival_ns)))]) |
        (.[0][0]|length)==384 and (.[0][1]|length)==30 and (.[0][2]|length)==30 and .[0]==.[1]' \
        "../staged-residual/local/local$n.json" "local$n.json" >/dev/null
done
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
rc=0
bash ../../../../benchmarks/decoder_panel/check-sequential.sh --fresh ../rebuilt-cores . >"$tmp" || rc=$?
[[ $rc == 1 ]]
cmp "$tmp" sequential.json
