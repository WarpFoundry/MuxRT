#!/usr/bin/env bash
set -euo pipefail
questions=$(realpath -e "${1:?holdout.json}")
cd "$(dirname "$0")"
bench=../../../../benchmarks/decoder_panel
panel=../../hyperflare-baseline/samples.json
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
checksum() { sha256sum <"$1" | cut -d' ' -f1; }
sha=$(checksum "$questions")
test "$sha" = bb7f26fce63974983ec17eb6ef5766e9a6eeb20397d606745037a2386e188c66
jq -e --slurpfile labels labels.json --arg sha "$sha" '
    .panel_sha256=$sha | .rows|=map(.length=(.tokens|length)|del(.tokens)) |
    .==$labels[0]' "$questions" >/dev/null
rc=0
bash "$bench/paired-graphs.sh" --report-peer-drift --require-reverse "$panel" "$questions" \
    0.8/pt2 0.8/onnx 0.8/source.json >"$tmp/report" || rc=$?
[[ $rc == 1 ]]
diff -u 0.8/report.json "$tmp/report"
cmp 0.8/pt2/peer.identity 0.8/onnx/peer.identity
cmp 0.8/weights.json ../installed-5ea78f6a/bundle/paired/weights.json
for n in 0.8 2 4; do
    if [[ $n == 0.8 ]]; then
        checkpoint=0.8/checkpoint.sha256
        jq '{quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
             rows:[.samples[]|{id,answer,token:.local}]}' 0.8/pt2/quality.json >"$tmp/pt2.json"
    else
        checkpoint=../direct-2b-4b/checkpoint$n.sha256
        for kind in pt2 onnx; do
            gzip -dc "$n/$kind.json.gz" >"$tmp/$kind.json"
            test "$(checksum "$tmp/$kind.json")" = "$(jq -er ".captures.$kind" "$n/build.json")"
            test "$(jq -r .timing_sha "$tmp/$kind.json")" = "$(checksum "$panel")"
        done
        diff -u <(jq -S "{execution,checkpoints}" "$n/build.json") \
            <(jq -S "{execution,checkpoints}" "../installed-graphs-5ea78f6a/$n/build.json")
        bash "$bench/check-restarts.sh" "$tmp/pt2.json" "$tmp/onnx.json" | diff - "$n/repeat.json"
    fi
    direct=$tmp/pt2.json
    if [[ $n != 0.8 ]]; then
        direct=$tmp/direct.json
        gzip -dc "direct/$n.json.gz" >"$direct"
        jq -se -f "$bench/validate-sequential.jq" "$direct" "$tmp/pt2.json" |
            jq -e 'all(.[]; .questions==[] and .timing_cases==[])' >/dev/null
        test "$(jq -r .timing_sha "$direct")" = "$(checksum "$panel")"
    fi
    jq -ces --arg sha "$sha" --arg model "$n" --arg digest "$(checksum "$checkpoint")" \
        -f control.jq "$questions" "$n/source.json" "$tmp/pt2.json" "$direct"
done
