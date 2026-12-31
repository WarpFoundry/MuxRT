#!/usr/bin/env bash
# Convert one fresh 96-request capture to per-request observations.
set -euo pipefail
[[ $# == 1 ]] || exit 2
src=$(realpath -e "$1")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
awk -f ../reference-lengths/graphs.awk "$src/windows" "$src/trace/"*.tsv >"$tmp/graphs"
{
    awk '$5=="_route_topk_triton_kernel"{print $1,"route"}
         $5~/tiered_moe_gather_kernel/{print $2,"gather"}' "$src/trace/"*.tsv
    awk 'NF!=3 || $2<=0 || $3<1769472 {exit 1} {print $1,"copy",$3}' "$src/batches"
} | LC_ALL=C sort -k1,1n -T "$tmp" |awk -f count.awk "$src/windows" - |
    jq -Rc 'split(" ")|map(tonumber)' >"$tmp/counts"
jq -ecs --slurpfile graphs "$tmp/graphs" --slurpfile counts "$tmp/counts" '
    if length!=96 or ($graphs|length)!=96 or ($counts|length)!=96 then error("incomplete capture") else
    to_entries[]|.value+$graphs[.key]+{loads:$counts[.key]} end' "$src/responses"
