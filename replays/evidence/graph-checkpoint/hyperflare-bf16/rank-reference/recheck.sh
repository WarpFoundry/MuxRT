#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    for kind in ranks ref candidate observed; do
        gzip -dc "$n.$kind.gz" >"$work/$kind"
    done
    jq -s --slurpfile current "../tied-allocation/local$n.json" \
        --slurpfile fresh "../rebuilt-cores/$n/peer$n.json" \
        --slurpfile prior "../direct-2b-4b/peer$n.json" \
        --slurpfile observed "$work/observed" --slurpfile variant "$work/candidate" --slurpfile ref "$work/ref" \
        -f compare.jq "$work/ranks" >"$work/summary"
    diff -u "$n.json" "$work/summary"
done
