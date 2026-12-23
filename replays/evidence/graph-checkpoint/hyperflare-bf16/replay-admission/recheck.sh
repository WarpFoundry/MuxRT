#!/usr/bin/env bash
# Compare the entire client response before summarizing wall-clock timings.
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
gzip -dc ../activation-window-4b-4b41dad9/4/holdout/pt2.json.gz >"$work/reference"
for run in next.1 prior.1 prior.2 next.2; do
    gzip -dc "$run.json.gz" >"$work/input"
    jq -se '
        def results: del(.first[].arrival_ns,.repeat[].arrival_ns);
        length==2 and (.[0]|results)==(.[1]|results) and
        (.[0].rows|length)==384 and
        all(.[1] | .first[],.repeat[]; (.arrival_ns|length)==16 and
            (.arrival_ns|sort)==.arrival_ns and .arrival_ns[0]>0)
    ' "$work/reference" "$work/input" >/dev/null
    jq -se -f ../direct-2b-4b/solo.jq "$work/input" "$work/reference" |
        jq -c --arg run "$run" '{run:$run,timings:.local.timings}'
done
