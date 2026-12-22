#!/usr/bin/env bash
# Reproduce the negative retention result from public reports and a local panel.
set -euo pipefail
panel=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
here=$(realpath ../../../../benchmarks/decoder_panel)
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
(cd .. && sha256sum -c history/history.sha256 >/dev/null)
mapfile -t history < <(awk '{print "../" $2}' history.sha256)
jq -e --rawfile hashes history.sha256 '
    .ready_for_timing==[] and .history_sha256==($hashes|split("\n")|map(select(length>0)|.[:64]))
' preflight.json >/dev/null
for graph in pt2 onnx; do
    rc=0
    "$here/archive-quality.sh" "$panel" ../graphs/reloaded.json "paired/$graph/quality.json" \
        "${history[@]}" >"$work/retained" || rc=$?
    test "$rc" = 1
    cmp "$work/retained" "$graph-history.json"
    jq -e --slurpfile plan preflight.json '
        .required==$plan[0].retention.required and .lost==$plan[0].retention.candidates.control.lost
    ' "$work/retained" >/dev/null
    rc=0
    "$here/paired.sh" ../../hyperflare-baseline/samples.json "$panel" \
        "paired/$graph"/{first,repeat,quality}.json >"$work/$graph" || rc=$?
    test "$rc" = 1
    jq -c '{quality,timing_ok,runs}' "$work/$graph"
done
rc=0
"$here/paired-graphs.sh" ../../hyperflare-baseline/samples.json "$panel" \
    paired/pt2 paired/onnx ../graphs/reloaded.json >"$work/report" 2>"$work/err" || rc=$?
test "$rc" -gt 1 && test ! -s "$work/report" || exit 1
grep -Fq 'graph sources disagree on question 4896 fields peer_logprob' "$work/err"
jq -es '
    map(.samples) | transpose | map(select(.[0]!=.[1])) |
    (map(.[0].id)==[4896,4832]) and all(.[]; (.[0]|del(.peer_logprob))==(.[1]|del(.peer_logprob)))
' paired/{pt2,onnx}/quality.json >/dev/null
