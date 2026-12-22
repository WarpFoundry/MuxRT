#!/usr/bin/env bash
# Reproduce the failed gate and compare both builds from archived captures.
set -euo pipefail
questions=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
bench=$(realpath ../../../../../benchmarks/decoder_panel)
source=../../graphs/reloaded.json
prompts=../../../hyperflare-baseline/samples.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for run in control bound; do
    pair=$run/paired
    (cd ../.. && sha256sum -c "window-service/capacity/$run/history.sha256" >/dev/null)
    mapfile -t previous < <(awk '{print "../../" $2}' "$run/history.sha256")
    rc=0
    bash "$bench/paired-graphs.sh" --report-peer-drift "$prompts" "$questions" \
        "$pair/pt2" "$pair/onnx" "$source" >"$work/report" || rc=$?
    [[ $rc == 1 ]]
    cmp "$work/report" "$pair/report.json"
    for side in pt2 onnx; do
        rc=0
        bash "$bench/archive-quality.sh" "$questions" "$source" "$pair/$side/quality.json" \
            "${previous[@]}" >"$work/history" || rc=$?
        [[ $rc == 1 ]]
        cmp "$work/history" "$run/$side-history.json"
        grep -Fxq "$(jq -er .worker "$run/direct.json")  $side/worker" "$pair/sha256.txt"
    done
    jq -e --argjson trial true --slurpfile archive "$run/pt2-history.json" \
        --slurpfile life "$run/lifecycle.json" --slurpfile p "$pair/pt2/residency.json" \
        --slurpfile o "$pair/onnx/residency.json" --slurpfile local "$pair/capacity.json" \
        --slurpfile peer "$run/peer-capacity.json" -f "$bench/bundle-verdict.jq" "$pair/report.json" >"$work/result"
    jq -e '.sampled_memory_ok and (.passed|not)' "$work/result" >/dev/null
    if [[ $run == control ]]; then
        jq 'del(.sampled_memory_ok)' "$work/result" | cmp - "$run/verdict.json"
    else
        cmp "$work/result" "$run/verdict.json"
    fi
    jq -e '.requests==1152 and .changed==[]' "$run/panel-windows.json" >/dev/null
    jq -e '.requests==175 and .changed==[] and .scores==[]' "$run/windows.json" >/dev/null
    jq -e '.requests==16 and .changed==[]' "$run/fragments.json" >/dev/null
done
jq -es '.[0].replies==.[1].replies and .[0].worker!=.[1].worker and .[0].host==.[1].host' \
    control/direct.json bound/direct.json
jq -es --slurpfile gate bound/verdict.json --slurpfile report scored/report.json \
   --rawfile hashes bound/history.sha256 --arg peer "$(sha256sum <bound/paired/onnx/quality.json|cut -d' ' -f1)" '
   ([.[0].answers[] | [.id,.token,.logprob]]==[.[1].samples[] | [.id,.local,.local_logprob]]) and
   ($report[0].history_sha256==[$hashes|split("\n")[]|select(length>0)|split(" ")[0]]) and
   ($report[0].repeat_peer_sha256==[$peer]) and
   ($report[0].retention.peer_score_drift==$gate[0].peer_score_drift) and
   ($report[0].retention.candidates.scored.lost==$gate[0].history.lost) and
   ($report[0].ready_for_timing==[])' scored/quality.json bound/paired/pt2/quality.json
