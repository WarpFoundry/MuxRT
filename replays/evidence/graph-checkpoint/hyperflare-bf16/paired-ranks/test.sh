#!/usr/bin/env bash
set -euo pipefail
ax=$(realpath -e "$1")
panels=$(realpath -e "$2")
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
bash replay.sh "$ax" "$panels"
cp ./*.gz "$work/"
reject() {
    if bash replay.sh "$ax" "$panels" "$work" >"$work/out" 2>&1; then
        echo "accepted $1" >&2
        exit 1
    fi
    grep -q 'inconsistent panel or ranking' "$work/out"
    cp "$1" "$work/"
}
gzip -dc 2.ref.gz | jq -c 'if input_line_number==1 then .[1][0]=.[0][0] else . end' |
    gzip -n >"$work/2.ref.gz"
reject 2.ref.gz
gzip -dc 2.top.gz | head -n -1 | gzip -n >"$work/2.top.gz"
reject 2.top.gz
gzip -dc 4.json.gz | jq -c '.[384][2]+=0.01' | gzip -n >"$work/4.json.gz"
reject 4.json.gz
