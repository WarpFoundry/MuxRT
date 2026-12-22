#!/usr/bin/env bash
set -euo pipefail
panel=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
(cd .. && sha256sum -c window-rounding/archive.sha256 >/dev/null && sha256sum -c window-service/trial/history.sha256 >/dev/null)
test "$(sha256sum "$panel"|cut -d' ' -f1)" = "$(jq -r .retention.panel_sha256 fresh.json)"
cmp original/quality.json ff/quality.json
cmp original/quality.json bf16/quality.json
cmp divide/quality.json fp32/quality.json
cmp divide/quality.json state/quality.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
gzip -dc final-output.gz >"$work/final"
gzip -dc final-reverse.gz | tac | cmp - "$work/final"
gzip -dc original-output.gz | jq -es --slurpfile fixed "$work/final" --slurpfile q ../window-service/trial/paired/pt2/quality.json '
    . as $old | $q[0].samples as $ref |
    [range(384) as $j | ($j*2) as $i |
       {full:$old[$i].ok,small:$old[$i+1].ok,
        fixed:$fixed[$i].ok,short:$fixed[$i+1].ok,
        reference:{token_ids:[$ref[$j].local],token_logprobs:[$ref[$j].local_logprob]}}] |
    ($old|length)==768 and ($fixed|length)==768 and
    all(.[]; .full==.reference and .fixed==.reference and .short==.reference) and
    (map(select(.full.token_ids!=.small.token_ids))|length)==21 and
    (map(select(.full.token_logprobs!=.small.token_logprobs))|length)==312'
jq -es 'map([.samples[].local|[.ids,.token_logprobs]]) | .[0]==.[1]' trace.json ../window-service/trial/paired/pt2/first.json
jq -e '.changed==[] and .scores==[] and .requests==175' windows.json
mapfile -t history < <(awk '{print "../"$2}' ../window-service/trial/history.sha256)
history+=(../window-service/{standard,trial}/paired/{pt2,onnx}/quality.json)
mapfile -t archive < <(awk '{print "../"$2}' archive.sha256)
fresh=(original ff state divide fp32 bf16 suffix split)
for id in "${fresh[@]}"; do archive+=("$id/quality.json");done
sha256sum "${history[@]}" | cut -d' ' -f1 | jq -R . | jq -es --slurpfile a all.json '.==$a[0].history_sha256'
jq -sc '[.[]|.samples[]|select(.peer==.answer)|.id]|unique' "${history[@]}" >"$work/required"
jq -es --slurpfile p "$panel" --slurpfile r "$work/required" --slurpfile report all.json '
    $p[0] as $panel | $report[0] as $out |
    [$panel.rows[].id] as $ids |
    if any(.[]; .panel_sha256!=$out.retention.panel_sha256 or .orders!=["forward","reverse"] or
        [.answers[].id]!=$ids) then error("misaligned answers") else . end |
    [.[]|[.answers|to_entries[]|.key as $i|.value|
        select(.token==$panel.letters[$panel.rows[$i].answer])|.id]] as $correct |
    def bound(group):
        $panel.rows|group_by(group)|map(map(.id) as $bucket|
            [$correct[]|(($bucket-($bucket-$r[0]))-.)|length]|min)|add;
    def size: .tokens|length;
    def tail: size%16 | if .==0 then 0 elif .<=8 then 1 else 2 end;
    def extent: size|log2|ceil;
    ($r[0]|length)==109 and ($correct|length)==34 and
    ([$correct[]|($r[0]-.)|sort]|sort)==([$out.retention.candidates[].lost]|sort) and
    (bound(0))==$out.shape_bounds.fixed.minimum_lost and
    (bound(extent))==$out.shape_bounds.power_of_two.minimum_lost and
    (bound(tail))==$out.shape_bounds.tail.minimum_lost and
    (bound([extent,tail]))==$out.shape_bounds.combined.minimum_lost' "${archive[@]}"
