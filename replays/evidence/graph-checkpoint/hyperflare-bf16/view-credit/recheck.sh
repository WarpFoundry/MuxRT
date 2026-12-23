#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for size in 0.8 2 4; do
    files=("base$size.json.gz" "limited$size.json.gz")
    [[ $size != 4 ]] || files+=(compact4.json.gz)
    gzip -dc "${files[@]}" | jq -ces --arg size "$size" --slurpfile ref "../tied-allocation/local$size.json" '
        def outputs: [.first,.repeat]|map(map(del(.arrival_ns)));
        def valid:
            .timing_sha==$ref[0].timing_sha and .tokenizer==$ref[0].tokenizer and
            outputs==($ref[0]|outputs) and all((.first,.repeat);
                length==30 and all(.[]; (.arrival_ns|length)==16 and
                    (.arrival_ns|.==sort and .[0]>0 and all(.[];floor==.))));
        def median:sort| (.[3]+.[4])/2000000;
        def timing: [.first,.repeat] | map(.[6:]|to_entries|group_by(.key%3)|
            map({first:(map(.value.arrival_ns[0])|median),
                 decode15:(map(.value.arrival_ns[15]-.value.arrival_ns[0])|median)}));
        if length!=(if $size=="4" then 3 else 2 end) or (all(.[];valid)|not) or
            ($size=="4" and (.[2].rows!=$ref[0].rows or (.[2].rows|length)!=384))
        then error("different responses or incomplete timings") else
            {size:$size,base:.[0]|timing,limited:.[1]|timing} +
            (if $size=="4" then {compact:.[2]|timing} else {} end)
        end'
done
