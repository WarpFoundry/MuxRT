#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp frozen/inputs.sha256 ../../frozen-decoder/inputs.sha256
cmp frozen/onnx.json frozen/pt2.json
cmp frozen/onnx-prefix.jsonl frozen/pt2-prefix.jsonl
jq -es --slurpfile reference ../../frozen-decoder/reference.json --slurpfile generated frozen/pt2.json '
    length==88 and (map(.ok.token_ids[0])==($reference[0]|flatten)) and
    ([$generated[0].answers[].token_ids]==$reference[0])' frozen/pt2-prefix.jsonl
cmp <(grep -v '  reference.json$' frozen/inputs.sha256) <(grep -v '  reference.json$' old-env/inputs.sha256)
(cd old-env && grep '  reference.json$' inputs.sha256 | sha256sum -c -)
jq -es '.[0].source_replay as $a | .[1].source_replay as $b |
    $a.total==384 and $b.total==384 and $a.changed==[] and ($b.changed|length)==24 and
    $a.program_sha256==$b.program_sha256 and $a.operators_sha256==$b.operators_sha256 and
    $a.panel_sha256==$b.panel_sha256 and $a.reference_sha256==$b.reference_sha256 and
    all(.[]; .ready_for_service_test==[] and .retention.required==109)' verified.json mismatch.json
for plan in base boundaries; do
    jq -es '.[0].runs as $a|.[1].runs as $b |
        ($a|map(.rows))==[13,16,128,512] and ($a|map(.trace_sha256))==($b|map(.trace_sha256))' \
        "$plan/replay.json" "old-env/$plan.json"
    jq -e --arg plan "$plan" --slurpfile report verified.json '
        .total==384 and .correct==$report[0].retention.candidates[$plan].correct and
        ([.answers[]|select(.correct)]|length)==.correct' "$plan/quality.json"
done
