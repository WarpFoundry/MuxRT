#!/usr/bin/env bash
# Each table cell spans both imports and both question orders.
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for n in 0.8 2 4; do
    if [[ $n == 0.8 ]]; then
        small=../dual-panel-5ea78f6a/bundle
        files=("$small/paired/report.json" "$small/holdout/report.json")
        jq -e '.positions_per_order==864 and .graphs==["pt2","onnx"] and
            .orders==["forward","reverse"]' "$small/holdout/direct.json" >/dev/null
    else
        files=("$n/questions/comparison.json" "$n/holdout/comparison.json")
    fi
    jq -ers --arg n "$n" '
        def range_str: unique|[min,max]|unique|map(tostring)|join("–");
        def scores:
            if has("checks_passed") then
                {mux:([(.pt2,.onnx).local|.forward,.reverse]|range_str),
                 hf:([(.pt2,.onnx).peer|.forward,.reverse]|range_str),
                 lost:([.pt2.lost[],.onnx.lost[]]|unique|length)}
            else
                {mux:([(.pt2,.onnx).quality.local]|range_str),
                 hf:([(.pt2,.onnx).quality.peer]|range_str),
                 lost:([(.pt2,.onnx).quality.lost[]]|unique|length)}
            end;
        (.[0]|scores) as $dev | (.[1]|scores) as $held |
        (.[2:]|map(select(.model==$n))|if length!=1 then error("missing control") else .[0] end) as $c |
        if $held.mux!=($c.source_to_graph.after|tostring) then error("changed holdout") else . end |
        (if $n=="0.8" then $held.mux else $c.source_to_direct.after end) as $direct |
        [$n+"B",$dev.hf,$dev.mux,$dev.lost,$held.hf,$held.mux,$held.lost],
        [$n+"B",$c.source_to_graph.before,$direct,$held.mux,($c.source_to_graph.lost|length)] |
        "| " + (map(tostring)|join(" | ")) + " |"
    ' "${files[@]}" ../holdout-5ea78f6a/comparisons.jsonl
done
