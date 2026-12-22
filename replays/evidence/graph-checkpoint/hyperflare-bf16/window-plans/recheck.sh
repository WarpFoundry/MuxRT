#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp before/quality.json planned/quality.json
cmp before/quality.json sliced/quality.json
cmp balanced/quality.json shared/quality.json
cmp trial/quality.json ../source-contract/base/quality.json
cmp before/verify/pt2.json planned/verify/pt2.json
jq -es '([.[0].answers[]|select(.correct)|.id]-[.[1].answers[]|select(.correct)|.id])==[] and
    [.[].correct]==[105,108]' before/quality.json shared/quality.json
for plan in before planned canonical sliced balanced shared trial; do
    jq -e --arg plan "$plan" --slurpfile gate screen.json '
       .total==384 and .invalid==0 and .correct==$gate[0].retention.candidates[$plan].correct and
       .correct==([.answers[]|select(.correct)]|length)' "$plan/quality.json" >/dev/null
    for kind in verify holdout; do
        run=$plan/$kind
        [[ -d $run ]] || continue
        src=../../frozen-decoder
        refs=$src
        if [[ $kind == holdout ]]; then
            refs=../attention-slices/topology
            src=$refs/final-extra
        fi
        cmp "$src/inputs.sha256" "$run/inputs.sha256"
        if [[ $plan == before ]]; then
            jq -e '.requests==66 and (.changed|length)==21' "$run/pt2-windows.json"
            continue
        fi
        jq -e --slurpfile r "$refs/reference.json" '
            .requests==6*($r[0]|length) and .caps==[512,127,17,15,7,1] and .changed==[]' "$run/pt2-windows.json" >/dev/null
        jq -es --slurpfile reference "$refs/reference.json" --slurpfile report "$run/comparison.json" '
            ($reference[0]|flatten) as $r | length==($r|length) and length==$report[0].positions and
            ([to_entries[] | select(.value.ok.token_ids[0]!=$r[.key])|.key]==
             [$report[0].full_mismatches[]|.prompt*8+.step]) and $report[0].state_mismatches==[]
        ' "$run/pt2-prefix.jsonl" >/dev/null
    done
done
for plan in before planned shared; do
    jq -es --arg p "$plan" 'map(.requests)==[175,16,1152] and
        ([.[0].changed,.[0].scores,.[1].changed,.[2].changed]|map(length))==
        (if $p=="before" then [9,100,16,328] else [0,0,0,0] end)' "$plan"/{windows,fragments,panel}.json
done
