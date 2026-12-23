#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for i in 1 2 3; do
    gzip -dc "peer$i.json.gz" >"$work/$i.json"
    jq -se -f ../direct-2b-4b/solo.jq ../tied-allocation/local0.8.json "$work/$i.json" |
        jq -e '.lost==[] and .peer.forward==106 and .peer.reverse==106 and
               .local.forward==109 and .local.reverse==109' >/dev/null
done
rc=0
bash ../../../../benchmarks/decoder_panel/check-restarts.sh "$work"/{1,2,3}.json >"$work/report" || rc=$?
[[ $rc == 1 ]]
diff -u report.json "$work/report"
for n in 2 4; do
    tool=../../../../benchmarks/decoder_panel/check-restarts.sh
    bash "$tool" "../direct-2b-4b/local$n.json" "../rebuilt-cores/local/local$n.json" >/dev/null
    rc=0
    bash "$tool" "../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json" >"$work/peer" || rc=$?
    [[ $rc == 1 ]]
    jq -e --arg size "$n" '
        ([.question_ids,.question_scores,.timing_ids,.timing_scores]|map(length))==
        (if $size=="2" then [11,383,6,30] else [1,132,1,30] end)' "$work/peer" >/dev/null
done
