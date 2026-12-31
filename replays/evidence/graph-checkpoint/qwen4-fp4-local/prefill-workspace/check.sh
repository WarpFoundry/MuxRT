#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
# Two intersecting kernel ranges, an overlapping upload, a gap and a readout.
echo "100 16 1 1" >"$tmp/times"
cat >"$tmp/activities" <<'EOF'
110 150 1 128 grouped_wave
120 160 1769472 1 @copy
140 155 1 64 EncodingE2
175 180 993280 2 @copy
EOF
awk -f activity.awk "$tmp/times" "$tmp/activities" |cmp - <(echo "0 16 2 1 1 80 45 45 35 15 0 40 0 0 0")
if head -3 "$tmp/activities"|awk -f activity.awk "$tmp/times" - &>/dev/null;then exit 1;fi
if tac "$tmp/activities"|awk -f activity.awk "$tmp/times" - &>/dev/null;then exit 1;fi
for name in baseline wide;do
    jq -R 'split(" ")|map(tonumber)' "$name.txt" |
        jq -es --slurpfile req lengths.txt -f summary.jq | cmp - "$name.json"
done
jq -R 'split(" ")|map(tonumber)' wide.txt |
    jq -es --slurpfile ref ../gb206-replay/device/prefill.json -f budget.jq | cmp - budget.json
git -C ../../../../.. archive e123b8247108c19d3b260b67fb57f2888ec60283 extensions/mixed-moe |
    tar -x -C "$tmp"
(cd "$tmp/extensions/mixed-moe"; sha256sum -c "$OLDPWD/sources.sha256")
cd service
for name in base1 candidate1 candidate2 base2; do
    gzip -dc "$name.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../../input-cache/inputs1.jsonl.gz) \
        --slurpfile panel ../../../hyperflare-baseline/samples.json \
        -f ../../routed-batches/timing.jq >"$tmp/$name.json"
    gzip -dc "$name.jsonl.gz" | jq -es -f ../../request-pressure/pressure.jq >"$tmp/$name-pressure.json"
done
gzip -dc {base,candidate}{1,2}.jsonl.gz | jq -es -f ../../packed-scale/service.jq >"$tmp/paired.json"
for report in "$tmp"/*.json; do cmp "$report" "$(basename "$report")"; done
cat paired.json
