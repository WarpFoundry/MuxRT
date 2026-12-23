#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash ../direct-2b-4b/recheck.sh >/dev/null
for n in 0.8 2 4; do
    bash ../../import-replay/verify.sh "$n"
    gzip -dc "../../import-replay/$n.jsonl.gz" | sha256sum | sed "s/  -$/  $n.check/" | grep -Fxf - direct.sha256 >/dev/null
    peer=/dev/null
    if [[ $n != 0.8 ]]; then peer="../direct-2b-4b/summary$n.json"; fi
    gzip -dc "$n.json.gz" | jq -ce --arg size "$n" --slurpfile peer "$peer" --slurpfile ref "../resident-views/local$n.json" '
        def median: sort | (.[3]+.[4])/2000000;
        def outputs: map([.ids,.token_logprobs]);
        if length!=2 or any(.[];
            length!=30 or outputs!=($ref[0].first|outputs) or
            any(.[]; (.arrival_ns|length)!=16 or (.arrival_ns|sort)!=.arrival_ns or
                any(.arrival_ns[]; type!="number" or .<=0)))
        then error("invalid trace or changed output") end |
        map(. as $run | [range(3) as $j |
            [range(6+$j;30;3) as $i | $run[$i].arrival_ns] |
            {tokens:[16,128,512][$j],first_ms:(map(.[0])|median),decode15_ms:(map(.[15]-.[0])|median)}]) as $runs |
        if $size=="0.8" then {size:$size,runs:$runs}
        else
            [range(2) as $i | range(3) as $j |
                $peer[0].peer.timings[$i][$j] as $p | $runs[$i][$j] |
                if .tokens!=$p.tokens then error("input length mismatch") end |
                (.first_ms<=$p.first_ms), (.decode15_ms<=$p.decode15_ms)] |
            if length!=12 or (all|not) then error("archived timing regression")
            else {size:$size,runs:$runs,passed:length} end
        end'
done
