#!/usr/bin/env bash
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
driver=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for size in 0.8 2 4; do
    ref=../staged-residual/local/local$size.json
    test "$(sha256sum <"$q"|cut -d' ' -f1)" = "$(jq -er .quality_sha "$ref")"
    gzip -dc "$size.jsonl.gz" >"$work/raw"
    jq -es --slurpfile panel "$q" --argjson count 3 \
        -f "$driver/panel-windows.jq" "$work/raw" >"$work/report"
    cmp "$work/report" "$size.json"
    jq -e '.changed==[]' "$work/report" >/dev/null
    jq -es --slurpfile panel "$q" --slurpfile ref "$ref" '
        . as $raw | $ref[0].rows as $rows |
        ($rows|length)==384 and all(range(1152);
            . as $i | ($i/3|floor) as $j | $rows[$j] as $expected |
            $expected.id==$panel[0].rows[$j].id and
            $raw[$i].ok.token_ids[0]==$expected.token and
            $raw[$i].ok.token_logprobs[0]==$expected.score)
    ' "$work/raw" >/dev/null
    echo "$size passed"
done
