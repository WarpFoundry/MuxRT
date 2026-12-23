#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for n in 0.8 2 4; do
    jq -es 'map([.rows, (.first,.repeat|map(del(.arrival_ns)))]) |
        (.[0][0]|length)==384 and (.[0][1]|length)==30 and (.[0][2]|length)==30 and .[0]==.[1]' \
        "../warp-tiles/local$n.json" "local$n.json" >/dev/null
done
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
rc=0
bash ../../../../benchmarks/decoder_panel/check-sequential.sh --fresh ../rebuilt-cores . >"$tmp" || rc=$?
[[ $rc == 1 ]]
cmp "$tmp" sequential.json
