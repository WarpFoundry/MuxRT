#!/usr/bin/env bash
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
(cd .. && sha256sum -c --quiet paired-reverse/history.sha256)
mapfile -t prior < <(sed 's@^.*  @../@' history.sha256)
[[ ${#prior[@]} == 89 ]]
cmp paired/pt2/peer.identity paired/onnx/peer.identity
cmp paired/weights.json ../paired-candidate/bundle/paired/weights.json
jq -e '.checkpoints.pt2==.checkpoints.onnx' manifest.json >/dev/null
status=0
bash "$b/paired-graphs.sh" --report-peer-drift --require-reverse ../../hyperflare-baseline/samples.json \
    "$q" paired/pt2 paired/onnx ../greedy/source.json >"$work/report" || status=$?
cmp "$work/report" paired/report.json
[[ $status == 1 ]]
jq -e '.timing_ok and (.quality_ok|not) and .peer_score_drift==[4896] and
       .pt2.score_drift.peer.questions==[4896] and .onnx.score_drift.peer.questions==[]' "$work/report" >/dev/null
for k in pt2 onnx; do
    jq -r --arg k "$k" '.checkpoints[$k]|to_entries[]|"\(.value)  \($k)/\(.key)"' manifest.json >"$work/checkpoint"
    grep -Fxf "$work/checkpoint" paired/sha256.txt | cmp - "$work/checkpoint"
    jq -e '.worker_mib==1648 and .peer_mib==1658 and .interval_ms==10 and
           .worker_samples>0 and .peer_samples>0' "paired/$k/residency.json" >/dev/null
    bash "$b/archive-quality.sh" "$q" ../greedy/source.json "paired/$k/quality.json" "${prior[@]}" >"$work/history"
    cmp "$work/history" retention.json
done
