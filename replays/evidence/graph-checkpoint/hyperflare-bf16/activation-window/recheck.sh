#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for n in 2 4; do
    gzip -dc "$n.time.gz" | jq -c --arg n "$n" -f timing.jq
done
gzip -dc 4.window.gz | jq -c -f window.jq
gzip -dc service.gz | jq -c -f service.jq
for n in 2 4; do
    gzip -dc "$n.production.gz" "../causal-first-window/$n/pt2.json.gz" | jq -ces --arg n "$n" '
        def answers:map([.ids,.token_logprobs]);
        if length!=2 or (.[0]|length)!=30 or (.[0]|answers)!=(.[1]|answers) or
            any(.[0][]; (.ids|length)!=16 or (.arrival_ns|length)!=16 or (.token_logprobs|length)!=16)
        then error("unexpected generation") else
            {size:$n,positions:480,first_ms:([range(8;30;3) as $i|.[0][$i].arrival_ns[0]]|sort|(.[3]+.[4])/2000000)}
        end'
done
