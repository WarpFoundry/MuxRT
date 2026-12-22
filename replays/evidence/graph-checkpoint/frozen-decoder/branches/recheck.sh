#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=../../hyperflare-bf16
for v in odd oddTrial;do
    old="$root/history/paired/pt2/quality.json"
    if [[ $v == odd ]];then old="$root/prefill-replay/standard/paired/pt2/quality.json";fi
    jq -e --slurpfile old "$old" '
        .total==384 and .orders==["forward","reverse"] and
        .panel_sha256==$old[0].panel_sha256 and
        [.answers[]|[.id,.token]]==[$old[0].samples[]|[.id,.local]]
    ' "$v.json" >/dev/null
done
jq -es 'length==352 and all(.[]; (.[1]==.[2])==(.[1]==.[3])) and
    (map(select(.[1]==.[3]))|length)==345' holdout.jsonl
jq -es --slurpfile ref ../reference.json --slurpfile report comparison.json '
    length==88 and
    ([.[].ok.token_ids[0]] as $y | ($ref[0]|flatten) as $x |
     [range(88) as $i | select($y[$i]!=$x[$i])|[$x[$i],$y[$i]]])
    ==($report[0].full_mismatches|map([.expected,.full])) and
    ($report[0].full_mismatches|length)==2 and $report[0].state_mismatches==[]
' pt2-prefix.jsonl
