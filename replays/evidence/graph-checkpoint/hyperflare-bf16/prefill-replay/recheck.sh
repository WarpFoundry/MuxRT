#!/usr/bin/env bash
set -euo pipefail
questions=$(realpath -e "${1:?expected QUESTIONS}")
cd "$(dirname "$0")"
panel=../../../../benchmarks/decoder_panel
prompts=../../hyperflare-baseline/samples.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for build in standard trial; do
    pair=$build/paired
    cmp "$pair/weights.json" "../bundle-check/$build/paired/weights.json"
    for graph in pt2 onnx; do
        path="$pair/$graph"
        baseline="../bundle-check/$build/paired/$graph"
        status=0
        "$panel/paired.sh" "$prompts" "$questions" "$path"/{first,repeat,quality}.json >"$work/metrics" || status=$?
        test "$status" = 1
        cmp "$work/metrics" "$path/metrics.json"
        jq -es 'def choices: [.samples[]|[.id,.local,.local_logprob]];
                length==2 and (map(choices)|unique|length)==1' \
            "$baseline/quality.json" "$path/quality.json" >/dev/null
        jq -es 'def trace: [.samples[]|[.case,.local.ids,.local.token_logprobs]];
                length==3 and (map(trace)|unique|length)==1' \
            "$baseline/first.json" "$path/first.json" "$path/repeat.json" >/dev/null
    done
    status=0
    "$panel/paired-graphs.sh" "$prompts" "$questions" "$pair/pt2" "$pair/onnx" ../graphs/reloaded.json \
        >"$work/report" 2>"$work/error" || status=$?
    if [[ -s $pair/report.json ]]; then
        test "$status" = 1
        cmp "$work/report" "$pair/report.json"
    else
        test "$status" -gt 1
        test ! -s "$work/report"
        grep -Fq 'graph sources disagree' "$work/error"
        sed 's/^.*: graph sources/graph sources/' "$work/error"
    fi
done
