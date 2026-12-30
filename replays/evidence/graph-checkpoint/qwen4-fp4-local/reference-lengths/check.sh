#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for name in prefix edge trace native short;do
    gzip -dc "$name.jsonl.gz" >"$tmp/$name"
done
xz -dc trace.tsv.xz | awk -f graphs.awk windows.txt - >"$tmp/graphs"
xz -dc short.tsv.xz | awk -f graphs.awk short-windows.txt - >"$tmp/sg"
report() {
    jq -ne --slurpfile prefix "$tmp/prefix" --slurpfile edge "$tmp/edge" \
        --slurpfile trace "$tmp/trace" --slurpfile native "$tmp/native" \
        --slurpfile records ../gb206-replay/graph-precision.json \
        --slurpfile sg "$tmp/sg" --slurpfile short "$tmp/short" \
        --slurpfile answers ../routed-batches/questions-tokens.json \
        --slurpfile graphs "$tmp/graphs" -f report.jq
}
report | cmp - report.json
sed -i '1d' "$tmp/graphs"
if report >/dev/null 2>&1;then exit 1;fi
for artifact in worker plugin.json;do
    test "$(awk -v p="package/$artifact" '$2==p{print $1}' binaries.sha256)" = \
         "$(awk -v p="pair/package/$artifact" '$2==p{print $1}' ../preloaded-pairs/binaries.sha256)"
done
test "$(awk '$2=="flare"{print $1}' binaries.sha256)" = \
     "$(awk '$2=="flare"{print $1}' ../gb206-replay/binaries.sha256)"
bash panel.sh | cmp - panel.json
