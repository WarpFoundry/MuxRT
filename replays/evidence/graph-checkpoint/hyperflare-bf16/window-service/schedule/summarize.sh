#!/usr/bin/env bash
# One isolated, single-client process for each capture.
set -euo pipefail
grep -q '^flushed ' "$1"
awk '$1=="launch" && $8=="_grouped_rmsnorm_kernel"' "$1" | LC_ALL=C sort -nk2 |
awk '
function emit() {
    if (!id) return
    if (n!=48 || seen[id]++) exit 1
    print rows+0
}
$4!=id {emit();id=$4;n=0;rows=$6}
$6!=rows || $6!~/^(256|512)x1x1$/ {exit 1}
{n++}
END {emit()}' |
jq -es --slurpfile data "$2" '
    . as $graphs | $data[0] as $requests |
    if ($requests|map(.prefill_launches)|add)!=length then error("launch count") else
    [foreach $requests[] as $r (0; .+$r.prefill_launches;
        $r+{capacities:$graphs[.-$r.prefill_launches:.]})] |
    group_by(.id) | map({id:.[0].id,count:length,
        sequences:map(.capacities|join(","))|unique, scores:map(.logprob)|unique, tokens:map(.token)|unique}) |
    {requests:($requests|length),graphs:($graphs|length),
     changed_order:map(select(.sequences|length>1)|.id),
     changed_score:map(select(.scores|length>1)|.id),
     changed_token:map(select(.tokens|length>1)|.id)} end'
