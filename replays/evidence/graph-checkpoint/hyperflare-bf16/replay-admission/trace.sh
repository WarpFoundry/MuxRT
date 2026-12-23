#!/usr/bin/env bash
# Compile against the supplied headers. Both panels have the same scoring mode.
set -euo pipefail
include=$(realpath -e "$1")
panels=$(realpath -e "$2")
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
g++ -std=c++17 -I"$include" trace.cpp -o "$work/trace"
timing() {
    jq -r '.samples[].prompt | length' ../../hyperflare-baseline/samples.json
}
for set in holdout questions; do
    {
        timing
        jq -r '.rows,(.rows|reverse)|.[]|.tokens|length' "$panels/$set.json"
        timing
    } | "$work/trace" | awk -v set="$set" '
        $1>30 && $1<=798 { captures+=($3==1); hits+=($3>1) }
        $1>798 && $3==1 { print set, "capture", $2, "trial", int(($1-799)/3)+1 }
        END { if ($1!=828) exit 1; print set, "question captures",captures,"hits",hits }'
done
