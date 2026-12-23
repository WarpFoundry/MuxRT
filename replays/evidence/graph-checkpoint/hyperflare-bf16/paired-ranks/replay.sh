#!/usr/bin/env bash
set -euo pipefail
ax=$(realpath -e "$1")/evidence/alternating-panels
panels=$(realpath -e "$2")
records=$(realpath -e "${3:-$(dirname "$0")}")
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
sha=$(sha256sum "$panels"/{questions,holdout}.json | cut -d' ' -f1 | jq -Rsc 'split("\n")[:-1]')
for n in 2 4; do
    for file in top ref json; do gzip -dc "$records/$n.$file.gz" >"$work/$file"; done
    gzip -dc ../fresh-panels-5ea78f6a/"$n"/{questions,holdout}/pt2.json.gz >"$work/base"
    cat "$panels"/{questions,holdout}.json >"$work/inputs"
    jq -n --argjson sha "$sha" --slurpfile gate "$ax/ax$n.json" \
        --slurpfile top "$work/top" --slurpfile ref "$work/ref" --slurpfile scores "$work/json" \
        --slurpfile inputs "$work/inputs" --slurpfile baseline "$work/base" -f audit.jq >"$work/result"
    diff -u "$n.report.json" "$work/result"
done
