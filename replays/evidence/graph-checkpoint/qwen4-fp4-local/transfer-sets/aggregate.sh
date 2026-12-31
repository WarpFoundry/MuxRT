#!/usr/bin/env bash
set -euo pipefail
dir=$(realpath -e "$1")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export LC_ALL=C
sort -s -nk1,1 -T "$tmp" "$dir/trace/"*.tsv |awk -f graphs.awk "$dir/windows" - >"$tmp/graphs"
{ awk '$5=="_route_topk_triton_kernel"{print $1,"route"} $5~/tiered_moe_gather_kernel/{print $2,"gather"}' "$dir/trace/"*.tsv; awk '{print $1,"copy",$2,$3}' "$dir/batches"; }|LC_ALL=C sort -s -k1,1n -T "$tmp"|awk -f sets.awk "$dir/windows" - >"$tmp/sets"
jq -Rn -c --slurpfile responses "$dir/responses" --slurpfile graphs "$tmp/graphs" '
[inputs|split(" ")]|group_by(.[0]|tonumber) as $rows |
if ($rows|length)!=96 or ($graphs|length)!=96 or ($responses|length)!=96 then error("rows") else . end |
range(96) as $i |$rows[$i] as $x |$responses[$i]+{path:$graphs[$i],loads:($x|map(.[2]|tonumber)),
  stale:($x|map(.[3]|tonumber)),sets:($x|map(.[4]))}|
if (.loads|add)*1769472!=.bytes or (.launches//1)!=(.path|length) or
   (.loads|length)!=40*(.path|length) then error("counter mismatch") else . end' "$tmp/sets"
