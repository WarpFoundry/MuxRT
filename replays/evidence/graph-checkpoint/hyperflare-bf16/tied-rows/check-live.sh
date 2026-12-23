#!/usr/bin/env bash
# Recompute both outcomes. Exit 1 if any complete capture fails qualification.
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=$(realpath ../../../../benchmarks/decoder_panel)
pnl=../../hyperflare-baseline/samples.json
source_file=../greedy/source.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
manifest=fused-release/run-4/history.sha256
(cd ..;sha256sum -c --quiet "$manifest")
mapfile -t prior < <(sed 's@^.*  @../@' "../$manifest")
prior+=(../fused-release/run-4/paired/{pt2,onnx}/quality.json)
status=0
for run in run-1 run-2;do
    cmp "$run/peer.sha256" ../fused-release/run-4/peer.sha256
    cmp "$run/weights.json" ../fused-release/run-4/paired/weights.json
    rc=0
    bash "$b/paired-graphs.sh" --report-peer-drift "$pnl" "$q" "$run/pt2" "$run/onnx" "$source_file" >"$work/report" || rc=$?
    cmp "$run/report.json" "$work/report"
    jq --arg run "$run" '{run:$run,timing_ok,quality_ok,peer_score_drift,quality:.pt2.quality}' "$work/report"
    if ((rc));then status=1;fi
    for kind in pt2 onnx; do
        dir=$run/$kind
        [[ $(cat "$dir/base-mib.txt") == 1954 ]]
        grep -Fx "$(awk '/plugins\/hybrid\/worker/{print $1}' binaries.sha256)  $kind/worker" "$run/sha256.txt" >/dev/null
        bash "$b/archive-quality.sh" "$q" "$source_file" "$dir/quality.json" "${prior[@]}" >"$work/history"
        cmp "$dir/history.json" "$work/history"
        jq -e '.interval_ms==10 and .worker_samples>0 and .peer_samples>0 and .worker_mib>0 and .worker_mib<=.peer_mib' "$dir/residency.json" >/dev/null
    done
    prior+=("$run"/{pt2,onnx}/quality.json)
done
exit "$status"
