#!/usr/bin/env bash
# Compare recorded results without running either engine.
set -euo pipefail
questions=$(realpath -e "${1:?expected QUESTIONS}")
cd "$(dirname "$0")"
panel=../../../../benchmarks/decoder_panel
prompts=../../hyperflare-baseline/samples.json
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for path in gpu.csv peer.sha256 paired/weights.json; do
    cmp "standard/$path" "trial/$path"
done
for build in standard trial; do
    base=../prefix-replay/main
    if [[ $build == trial ]]; then base=../rotary/graph; fi
    grep -Ev '  [.]/(TRIAL[.]txt|plugins/(hybrid|gated-blocks)/worker)$' "$build/installed.sha256" >"$tmp/$build.files"
    grep -Ev '  (pt2|onnx)/worker$' "$build/paired/sha256.txt" >"$tmp/$build.inputs"
    pair=$build/paired
    status=0
    bash "$panel/paired-graphs.sh" "$prompts" "$questions" "$pair/pt2" "$pair/onnx" ../graphs/reloaded.json >"$tmp/report" || status=$?
    test "$status" = 1
    cmp "$tmp/report" "$pair/report.json"
    for graph in pt2 onnx; do
        jq -e --slurpfile q "$base/quality.json" --slurpfile peer standard/paired/pt2/quality.json '
          [.samples[]|[.id,.local]]==[$q[0].answers[]|[.id,.token]] and
          [.samples[]|[.id,.answer,.peer,.peer_logprob]]==[$peer[0].samples[]|[.id,.answer,.peer,.peer_logprob]]
        ' "$pair/$graph/quality.json" >/dev/null
        for run in first repeat; do
            jq -e --slurpfile t "$base/trace.json" --slurpfile peer standard/paired/pt2/first.json '
              [.samples[]|[.local.ids,.local.token_logprobs]]==[$t[0].samples[]|[.local.ids,.local.token_logprobs]] and
              [.samples[]|[.peer.ids,.peer.token_logprobs]]==[$peer[0].samples[]|[.peer.ids,.peer.token_logprobs]]
            ' "$pair/$graph/$run.json" >/dev/null
        done
    done
done
cmp "$tmp/standard.files" "$tmp/trial.files"
cmp "$tmp/standard.inputs" "$tmp/trial.inputs"
