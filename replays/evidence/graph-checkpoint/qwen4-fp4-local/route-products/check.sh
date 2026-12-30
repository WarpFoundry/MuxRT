#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gzip -dc capture.json.gz >"$tmp/data"
report() {
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile f1 ../gb206-replay/first-questions.json \
        --slurpfile f2 ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile capture "$1" -f report.jq
}
report "$tmp/data" | cmp - report.json
for edit in '.[0].modes[0].changed=1' '.[0].modes|=.[1:]' 'reverse' '.[0].modes[3].gap=-1';do
    jq "$edit" "$tmp/data" >"$tmp/bad"
    if report "$tmp/bad" >/dev/null 2>&1;then exit 1;fi
done
