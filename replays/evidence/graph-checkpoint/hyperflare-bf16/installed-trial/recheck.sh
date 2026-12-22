#!/usr/bin/env bash
set -euo pipefail
questions=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
bench=$(realpath ../../../../benchmarks/decoder_panel)
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cmp ../../frozen-decoder/inputs.sha256 bundle/topology/inputs.sha256
cmp bundle/installed.sha256 bundle/topology/installed.sha256
cmp bundle/topology/{pt2,onnx}.json
cmp bundle/topology/{pt2,onnx}-prefix.jsonl
jq -es --slurpfile r ../../frozen-decoder/reference.json --slurpfile a bundle/topology/pt2.json '
    length==88 and map(.ok.token_ids[0])==($r[0]|flatten) and
    [$a[0].answers[].token_ids]==$r[0]' bundle/topology/pt2-prefix.jsonl
(cd .. && sha256sum -c installed-trial/bundle/history.sha256 >/dev/null)
mapfile -t files < <(awk '{print "../" $2}' bundle/history.sha256)
pair=bundle/paired
rc=0
bash "$bench/paired-graphs.sh" --report-peer-drift ../../hyperflare-baseline/samples.json "$questions" \
    "$pair/pt2" "$pair/onnx" ../graphs/reloaded.json >"$work/report" || rc=$?
test "$rc" = 1
cmp "$pair/report.json" "$work/report"
for kind in pt2 onnx; do
    rc=0
    bash "$bench/archive-quality.sh" "$questions" ../graphs/reloaded.json "$pair/$kind/quality.json" \
        "${files[@]}" >"$work/history" || rc=$?
    test "$rc" = 1
    cmp "$work/history" "bundle/$kind-history.json"
    grep -Fxq "$(jq -er .worker bundle/direct.json)  $kind/worker" "$pair/sha256.txt"
done
jq -e --argjson trial true --slurpfile archive bundle/pt2-history.json --slurpfile life bundle/lifecycle.json \
    --slurpfile p "$pair/pt2/residency.json" --slurpfile o "$pair/onnx/residency.json" \
    --slurpfile local "$pair/capacity.json" --slurpfile peer bundle/peer-capacity.json \
    -f "$bench/bundle-verdict.jq" "$pair/report.json" | cmp - bundle/verdict.json
jq -e '.requests==1152 and .changed==[]' bundle/panel-windows.json
jq -e '.requests==175 and .changed==[] and .scores==[]' bundle/windows.json
jq -e '.requests==16 and .changed==[]' bundle/fragments.json
jq -e --arg pt2 "$(awk '$2=="exports/decoder.pt2"{print $1}' graphs.sha256)" \
    --slurpfile gate bundle/verdict.json --rawfile hist bundle/history.sha256 '
    .source_replay.program_sha256==$pt2 and .source_replay.total==384 and .source_replay.changed==[] and
    .history_sha256==[$hist|split("\n")[]|select(length>0)|split(" ")[0]] and
    .retention.peer_score_drift==$gate[0].peer_score_drift and
    .retention.required==$gate[0].history.required and .ready_for_service_test==[]' verified.json
for plan in ordered matrix; do
    jq -e --arg plan "$plan" --slurpfile report verified.json '
        .total==384 and .correct==$report[0].retention.candidates[$plan].correct and
        ([.answers[]|select(.correct)]|length)==.correct' "$plan/quality.json"
done
