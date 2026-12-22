#!/usr/bin/env bash
set -euo pipefail
panel=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
bench=$(realpath ../../../../benchmarks/decoder_panel)
prompts=../../hyperflare-baseline/samples.json
source=../graphs/reloaded.json
jq -es -f "$bench/windows.jq" {windows,replay}/run*.json | cmp - summary.json
work=$(mktemp)
trap 'rm -f "$work"' EXIT
for build in trial standard fixed subtile; do
    (cd .. && sha256sum -c "window-service/$build/history.sha256" >/dev/null)
    mapfile -t captures < <(awk '{print "../" $2}' "$build/history.sha256")
    expected=40
    if [[ $build == fixed ]]; then expected=44; fi
    if [[ $build == subtile ]]; then expected=46; fi
    test "${#captures[@]}" = "$expected"
    paired=$build/paired
    rc=0
    "$bench/paired-graphs.sh" --report-peer-drift "$prompts" "$panel" "$paired/pt2" "$paired/onnx" "$source" >"$work" || rc=$?
    cmp "$work" "$paired/report.json"
    test "$rc" = 1
    for kind in pt2 onnx; do
        jq -nc --slurpfile t "$paired/$kind/first.json" --slurpfile q "$paired/$kind/quality.json" '
            ([$t[0].samples[].local | {ok:{token_ids:.ids,token_logprobs:.token_logprobs}}] +
             [$q[0].samples[] | {ok:{token_ids:[.local],token_logprobs:[.local_logprob]}}]) |
            (. + reverse)[]' >"$work"
        test "$(sha256sum <"$work" | cut -d' ' -f1)" = "$(jq -r .replies "$build/direct.json")"
        grep -Fxq "$(jq -r .worker "$build/direct.json")  $kind/worker" "$paired/sha256.txt"
        grep -Fxq "$(jq -r .host "$build/direct.json")  host" "$paired/sha256.txt"
        rc=0
        "$bench/archive-quality.sh" "$panel" "$source" "$paired/$kind/quality.json" "${captures[@]}" >"$work" || rc=$?
        cmp "$work" "$build/$kind-history.json"
        test "$rc" = 1
    done
    cmp "$build/pt2-history.json" "$build/onnx-history.json"
    jq -e --slurpfile report "$paired/report.json" --slurpfile history "$build/pt2-history.json" \
          --slurpfile life "$build/lifecycle.json" '
      .passed==false and .quality_ok==false and .timing_ok==$report[0].timing_ok and
      .history==$history[0] and (.history.lost|length)>0 and .quality==$report[0].pt2.quality and
      .cycles==300 and .cycles==$life[0].progress[-1].cycles and
      .peer_score_drift==$report[0].peer_score_drift' "$build/verdict.json"
done
cmp trial/paired/weights.json fixed/paired/weights.json
cmp trial/peer.sha256 fixed/peer.sha256
cmp trial/resume.txt fixed/resume.txt
cmp trial/replay.txt fixed/replay.txt
jq -es '.[0].replies==.[1].replies and .[1].positions_per_order==864' trial/direct.json fixed/direct.json
jq -e '[.pt2.runs,.onnx.runs]|flatten|length==12 and all(.[];.first_ok and .decode_ok)' fixed/paired/report.json
cmp rebuild/first.sha256 rebuild/second.sha256
grep -Fxq "$(jq -r .worker rebuild/direct.json)  trial/gated-blocks/worker" rebuild/first.sha256
jq -es '.[0].worker!=.[1].worker and (.[0]|del(.worker))==(.[1]|del(.worker))' fixed/direct.json rebuild/direct.json
cmp fixed/graphs.sha256 subtile/graphs.sha256
cmp fixed/paired/weights.json subtile/paired/weights.json
cmp fixed/peer.sha256 subtile/peer.sha256
cmp fixed/resume.txt subtile/resume.txt
cmp fixed/replay.txt subtile/replay.txt
cmp ../subtile/windows.json subtile/windows.json
cmp ../subtile/slots.json subtile/fragments.json
grep -Fxq "$(awk '$2=="tested/gated-blocks/worker"{print $1}' ../subtile/inputs.sha256)  pt2/worker" subtile/paired/sha256.txt
jq -es '.[0].replies==.[1].replies and .[1].positions_per_order==864' fixed/direct.json subtile/direct.json
jq -e '.trial_checks==["direct","windows","fragments"] and .timing_ok' subtile/verdict.json
jq -es '.[0].orders==["forward","reverse"] and
    [.[0].answers[]|[.id,.token,.logprob]]==[.[1].samples[]|[.id,.local,.local_logprob]]' \
    subtile/scored/quality.json subtile/paired/pt2/quality.json
jq -es 'map([.samples[].local|[.ids,.token_logprobs]])|.[0]==.[1]' \
    subtile/scored/trace.json subtile/paired/pt2/first.json
cut -d' ' -f1 subtile/history.sha256 | jq -R . | jq -es --slurpfile report subtile/decision.json \
    --slurpfile verdict subtile/verdict.json '
  .==$report[0].history_sha256 and $report[0].ready_for_service_test==[] and
  $report[0].retention.candidates.scored.lost==$verdict[0].history.lost'
cmp subtile/scored/device.json subtile/paired/pt2/device.json
mapfile -t captures < <(awk '{print "../" $2}' subtile/history.sha256)
jq -es 'length==46 and ([.[]|[.samples[].local]]|unique|length)==4 and
        ([.[]|[.samples[]|[.local,.local_logprob]]]|unique|length)==6' "${captures[@]}"
