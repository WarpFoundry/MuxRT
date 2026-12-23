#!/usr/bin/env bash
# Reproduce the two independent captures, including negative decisions.
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=$(realpath ../../../../../benchmarks/decoder_panel)
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
status=0
for run in run-1 run-2;do
    for file in sha256.txt weights.json peer.sha256 peer-capacity.json capacity.json;do
        cmp "../run-1/$file" "$run/$file"
    done
    printf '%s\n' --scheduler-policy throughput | cmp - "$run/scheduler.txt"
    for kind in pt2 onnx;do
        cmp "../run-1/$kind/base-mib.txt" "$run/$kind/base-mib.txt"
        jq -e '.interval_ms==10 and .worker_samples>0 and .peer_samples>0 and
            .worker_mib>0 and .worker_mib<=.peer_mib' "$run/$kind/residency.json" >/dev/null
    done
    rc=0
    bash "$b/paired-graphs.sh" --report-peer-drift ../../../hyperflare-baseline/samples.json \
        "$q" "$run/pt2" "$run/onnx" ../../greedy/source.json >"$work/report" || rc=$?
    cmp "$run/report.json" "$work/report"
    jq --arg run "$run" '{run:$run,timing_ok,quality_ok,peer_score_drift,quality:.pt2.quality}' "$work/report"
    if ((rc));then status=1;fi
done
jq -es 'length==8 and (map(.samples|map(del(.peer_logprob)))|unique|length)==1' \
    {../,}run-{1,2}/{pt2,onnx}/quality.json >/dev/null
exit "$status"
