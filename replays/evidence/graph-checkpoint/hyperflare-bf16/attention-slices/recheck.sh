#!/usr/bin/env bash
# Check the archived decisions without running either inference service.
set -euo pipefail
panel=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
here=$(realpath ../../../../benchmarks/decoder_panel)
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
(cd .. && sha256sum -c history/history.sha256 >/dev/null)
mapfile -t history < <(awk '{print "../" $2}' ../history/history.sha256)
for graph in pt2 onnx; do
    rc=0
    "$here/archive-quality.sh" "$panel" ../graphs/reloaded.json "paired/$graph/quality.json" \
        "${history[@]}" >"$work/history" || rc=$?
    test "$rc" = 1
    cmp "$work/history" "$graph-history.json"
    rc=0
    "$here/paired.sh" ../../hyperflare-baseline/samples.json "$panel" \
        "paired/$graph"/{first,repeat,quality}.json >"$work/$graph" || rc=$?
    test "$rc" = 1
    jq -c '{quality,timing_ok,runs}' "$work/$graph"
done
jq -e '.progress[-1].cycles==300 and (.worker_memory|length)==2' life.json >/dev/null
for variant in verification test-topology final-data extra-verify extra-stage final-extra; do
    ref=../../frozen-decoder/reference.json
    [[ "$variant" == *extra* ]] && ref=topology/reference.json
    dir=topology/$variant
    jq -es --slurpfile s "$ref" --slurpfile a "$dir/pt2.json" --slurpfile r "$dir/comparison.json" '
        . as $actual | $s[0] as $src | $a[0].answers as $inc | $r[0] as $report |
        [range(length) as $i | ($i/8|floor) as $p | ($i%8) as $j |
          {prompt:$p,step:$j,expected:$src[$p][$j],full:$actual[$i].ok.token_ids[0],
           incremental:$inc[$p].token_ids[$j],same_prefix:($src[$p][:$j]==$inc[$p].token_ids[:$j])}] as $all |
        ($a[0].orders==["direct","service_reverse"]) and
        ($src|length)==($inc|length) and length==8*($src|length) and
        all($inc[]; (.token_ids|length)==8) and
        length==$report.positions and
        ($all|map(select(.same_prefix))|length)==$report.matching_prefix and
        ($all|map(select(.expected!=.full)))==$report.full_mismatches and
        ($all|map(select(.same_prefix and .expected!=.incremental)))==$report.incremental_mismatches and
        ($all|map(select(.same_prefix and .full!=.incremental)))==$report.state_mismatches
    ' "$dir/pt2-prefix.jsonl" >/dev/null
done
rc=0
"$here/paired-graphs.sh" ../../hyperflare-baseline/samples.json "$panel" paired/pt2 paired/onnx \
    ../graphs/reloaded.json >"$work/report" 2>"$work/error" || rc=$?
test "$rc" -gt 1 && test ! -s "$work/report" || exit 1
grep -Fq 'graph sources disagree on question 4691 fields peer_logprob' "$work/error"
jq -es 'map(.samples)|transpose|map(select(.[0]!=.[1])) |
    map(.[0].id)==[4691,4896] and all(.[]; (.[0]|del(.peer_logprob))==(.[1]|del(.peer_logprob)))' \
    paired/{pt2,onnx}/quality.json >/dev/null
jq -es '
  length==352 and all(to_entries[]; .value[1]==$ref[0][(.key/8|floor)][.key%8] and
      .value[3]==$before[.key].ok.token_ids[0]) and
  ([to_entries[]|select(.value[1]==.value[3] and .value[1]!=$after[.key].ok.token_ids[0])|.key]==[66,165,262])
' --slurpfile ref topology/reference.json --slurpfile before topology/extra-verify/pt2-prefix.jsonl \
  --slurpfile after topology/final-extra/pt2-prefix.jsonl ../../frozen-decoder/branches/holdout.jsonl
test "$(awk '$2=="final/gated-blocks/worker" {print $1}' topology/workers.sha256)" = \
     "$(awk '$2=="./plugins/gated-blocks/worker" {print $1}' installed.sha256)"
