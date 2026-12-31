#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for x in native events requests; do gzip -dc "$x.jsonl.gz" >"$tmp/$x"; done
report(){
    jq -L ../request-graphs -es --slurpfile events "$tmp/events" \
        --slurpfile catalog ../gb206-replay/graph-operands.json \
        --slurpfile native "$1" -f report.jq "$2"
}
report "$tmp/native" "$tmp/requests" | cmp - report.json
cmp verified.txt ../request-graphs/verified.txt
cmp profile.json ../request-graphs/profile.json
jq -c 'if .index==1 then .changed_scores=1 else . end' "$tmp/native" >"$tmp/drift"
if report "$tmp/drift" "$tmp/requests" &>/dev/null; then exit 1; fi
tac "$tmp/requests" >"$tmp/reversed"
if report "$tmp/native" "$tmp/reversed" &>/dev/null; then exit 1; fi
