#!/usr/bin/env bash
set -euo pipefail
questions=$(realpath -e "${1:?questions.json}")
archives=$(realpath -e "${2:?runtime and builder archive directory}")
cd "$(dirname "$0")"
bench=$(realpath ../../../../benchmarks/decoder_panel)
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
# Require the installed archive and all captures, including rejected runs.
(cd "$archives" && sha256sum -c "$(realpath "$OLDPWD/run-1/archives.sha256")")
bash "$bench/../../../.github/scripts/smoke-decoder.sh" 0.2.0 "$archives" "$work/install" >"$work/archives"
cmp "$work/archives" run-1/archives.sha256
(cd "$work/install/muxrt-0.2.0-linux-x86_64" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >"$work/installed"
cp ../local-0.2.0/bundle/history.sha256 "$work/expected"
(cd .. && sha256sum local-0.2.0/bundle/paired/{pt2,onnx}/quality.json) >>"$work/expected"
for run in run-*;do
    if [[ $run == run-3 ]];then
        (cd .. && sha256sum fused-release/conditioning.json) >>"$work/expected"
    fi
    [[ "$run" =~ ^run-[0-9]+$ && -d "$run" ]]
    cmp "$work/installed" "$run/installed.sha256"
    cmp "$work/archives" "$run/archives.sha256"
    cmp "$work/expected" "$run/history.sha256"
    (cd .. && sha256sum -c "fused-release/$run/history.sha256" >/dev/null)
    cmp ../../frozen-decoder/inputs.sha256 "$run"/topology/inputs.sha256
    cmp "$run"/installed.sha256 "$run"/topology/installed.sha256
    cmp "$run"/topology/{pt2,onnx}.json
    cmp "$run"/topology/{pt2,onnx}-prefix.jsonl
    jq -es --slurpfile r ../../frozen-decoder/reference.json --slurpfile a "$run"/topology/pt2.json '
        length==88 and map(.ok.token_ids[0])==($r[0]|flatten) and
        [$a[0].answers[].token_ids]==$r[0]' "$run"/topology/pt2-prefix.jsonl
    mapfile -t files < <(awk '{print "../" $2}' "$run"/history.sha256)
    pair="$run"/paired
    rc=0
    bash "$bench/paired-graphs.sh" --report-peer-drift ../../hyperflare-baseline/samples.json "$questions" \
        "$pair/pt2" "$pair/onnx" ../graphs/reloaded.json >"$work/report" || rc=$?
    jq -e --argjson rc "$rc" '$rc==(if .quality_ok and .timing_ok then 0 else 1 end)' "$work/report" >/dev/null
    cmp "$pair/report.json" "$work/report"
    for kind in pt2 onnx; do
        rc=0
        bash "$bench/archive-quality.sh" "$questions" ../graphs/reloaded.json "$pair/$kind/quality.json" \
            "${files[@]}" >"$work/history" || rc=$?
        test "$rc" = 0
        cmp "$work/history" "$run/$kind-history.json"
        grep -Fxq "$(jq -er .worker "$run"/direct.json)  $kind/worker" "$pair/sha256.txt"
    done
    jq -e --argjson trial false --argjson direct true --slurpfile archive "$run"/pt2-history.json --slurpfile life "$run"/lifecycle.json \
        --slurpfile p "$pair/pt2/residency.json" --slurpfile o "$pair/onnx/residency.json" \
        --slurpfile local "$pair/capacity.json" --slurpfile peer "$run"/peer-capacity.json \
        -f "$bench/bundle-verdict.jq" "$pair/report.json" | cmp - "$run"/verdict.json
    jq -e '.requests==1152 and .changed==[]' "$run"/panel-windows.json
    jq -e '.requests==175 and .changed==[] and .scores==[]' "$run"/windows.json
    jq -e '.requests==16 and .changed==[]' "$run"/fragments.json
    cmp "$run"/topology/{pt2,onnx}-windows.json
    jq -e '.requests==66 and .caps==[512,127,17,15,7,1] and .changed==[]' "$run"/topology/pt2-windows.json
    jq -e '.positions_per_order==864 and .graphs==["pt2","onnx"] and .orders==["forward","reverse"]' "$run/direct.json"
    jq -e '.positions==88 and .matching_prefix==88 and .state_mismatches==[] and .full_mismatches==[] and .incremental_mismatches==[]' "$run/topology/comparison.json"
    (cd .. && sha256sum "fused-release/$run"/paired/{pt2,onnx}/quality.json) >>"$work/expected"
    jq '{passed,timing_ok,quality_ok,peer_score_drift,quality,history}' "$run/verdict.json"
done
for size in 08 4; do
    jq -es 'length == 2 and (.[0].checkpoint == .[1].checkpoint) and
        (.[0].exports["decoder.onnx"] == .[1].exports["decoder.onnx"])' \
        "report-$size.json" "../local-0.2.0/report-$size.json"
done
cmp report-4.trace ../../grouped-recurrence/trace.json
cmp report-4.quality ../../grouped-recurrence/quality.json
jq -es '([.[0].answers[]|[.id,.token,.logprob]] == [.[1].samples[]|[.id,.local,.local_logprob]])' \
    report-08.quality "$pair/pt2/quality.json"
jq -es 'length==2 and ([.[0].samples[].local.ids]|flatten|length)==480 and
    ([.[0].samples[].local.ids]==[.[1].samples[].local.ids])' \
    report-08.trace "$pair/pt2/first.json"
cmp <(tail -6 graphs.sha256) <(grep -E '/(config.json|model.safetensors|tokenizer.json)$' "$pair/sha256.txt")
jq -e '.passed==true' "$run/verdict.json" >/dev/null
