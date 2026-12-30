#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for mode in a8 a16 terminal;do
    gzip -dc "$mode.json.gz" >"$tmp/$mode"
done
report() {
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile f1 ../gb206-replay/first-questions.json \
        --slurpfile f2 ../gb206-replay/second-questions.json \
        --slurpfile a8 "$tmp/a8" --slurpfile a16 "$tmp/a16" \
        --slurpfile terminal "$tmp/terminal" -f report.jq
}
report | cmp - report.json
jq '.[0].max_ids=[]' "$tmp/terminal" >"$tmp/bad"
mv "$tmp/bad" "$tmp/terminal"
if report >/dev/null 2>&1;then exit 1;fi
xz -dc ../reference-lengths/short.tsv.xz |
    awk -F '\t' '$3==15520 && $4==256 && $5~/MXFP8MultiRowTCGemvKernel/ {
        count[$6]++;key[$6]=$5
    } END {for (id in count) print id,count[id],key[id]}' |
    sort -n | cmp - kernels.txt
