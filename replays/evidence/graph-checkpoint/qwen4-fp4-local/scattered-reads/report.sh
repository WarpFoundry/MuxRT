#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
summarize() {
    local candidate=$1 offset=$2
    local -a a b
    for i in 1 2 3 4;do
        a+=("base$((i+offset)).jsonl.gz")
        b+=("$candidate$i.jsonl.gz")
    done
    {
        for side in a b;do
            local -n files=$side
            gzip -dc "${files[@]}" | jq -es -f ../queued-reads/pooled.jq
            for f in "${files[@]}";do
                gzip -dc "$f" | jq -es '.[0].result.arrival_ns[0]/1e9'
            done | jq -s .
        done
        jq -n --slurpfile b3 <(gzip -dc "${a[0]}") --slurpfile q1 <(gzip -dc "${b[0]}") \
              --slurpfile b4 <(gzip -dc "${a[1]}") --slurpfile q2 <(gzip -dc "${b[1]}") \
              --slurpfile b5 <(gzip -dc "${a[2]}") --slurpfile q3 <(gzip -dc "${b[2]}") \
              --slurpfile b6 <(gzip -dc "${a[3]}") --slurpfile q4 <(gzip -dc "${b[3]}") \
              -f ../queued-reads/paired.jq
    } | jq -es --arg name "$candidate" 'select(length==5) |
        {trial:$name,control:.[0],first_request_s:{control:.[1],trial:.[3]},candidate:.[2],paired:.[4]}'
}
{ summarize lane 0; summarize gather 4; } | jq -es 'select(length==2)'
