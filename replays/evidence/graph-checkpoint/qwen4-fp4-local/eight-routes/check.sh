#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
git -C ../../../../.. show 1dc7597c570b7b4affb49ac3cd78734c627bc6c5:extensions/mixed-moe/experts.cuh >"$tmp/experts.cuh"
gzip -dc paired.patch.gz|patch --batch --fuzz=0 -s -p1 -d "$tmp"
{
    sha256sum <"$tmp/experts.cuh"
    sed 's/route_group<8,down,false,steps>/route_group<8,down,false,1>/' "$tmp/experts.cuh"|sha256sum
} |cmp - source.sha256
for name in base lean paired;do
    gzip -dc "$name.jsonl.gz" >"$tmp/$name.jsonl"
    jq -c 'del(.ms,.elapsed_ms)' "$tmp/$name.jsonl" |cmp - \
        <(gzip -dc ../expert-retention/base.jsonl.gz|jq -c 'del(.ms,.elapsed_ms)')
    jq -es --slurpfile base "$tmp/base.jsonl" -f ../expert-retention/score.jq "$tmp/$name.jsonl" |
        jq '.retained' |cmp - "$name.json"
done
