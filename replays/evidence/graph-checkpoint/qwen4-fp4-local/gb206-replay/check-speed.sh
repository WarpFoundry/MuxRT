#!/usr/bin/env bash
set -euo pipefail
bin=$(realpath -e "${1:?expected path to q4-speed}")
cd "${2:-$(dirname "$0")}"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for dir in pairs device;do
    gzip -dc "$dir/jsonl.gz" >"$tmp/rows"
    "$bin" local-report "$tmp/rows" | cmp - "$dir/report.json"
    if "$bin" report "$tmp/rows" >/dev/null 2>&1;then exit 1;fi
    jq -es --slurpfile service model.json 'length==5 and all(.[];
        .profile==$service[0].flare and .root==$service[0].root and .max_model_len==2048 and
        (.clamps|length)==7 and all(.clamps[];.=="0"))' "$dir/snapshots.jsonl" >/dev/null
    gzip -dc "$dir/resources.gz" |
        jq -s 'group_by(.root)|map({start:.[0].mono_ns,samples:length,missing:map(select(.rss==null))|length,
            rss:map(.rss)|max,swap:map(.swap)|max,vram:map(.vram)|max})|sort_by(.start)' |
        cmp - "$dir/resources.json"
    jq -e 'length==10 and all(.[];.samples>.missing and .vram>0 and .rss>0)' "$dir/resources.json" >/dev/null
    test "$(grep -c 'Verify stored data.*32.0 GiB' "$dir/startup.txt")" = 5
done
split -d -l 9 "$tmp/rows" "$tmp/arm"
for idx in {00..09};do
    xz -dc "device/$idx.tsv.xz" >"$tmp/$idx.tsv"
    printf '%s\t%s\n' "$tmp/arm$idx" "$tmp/$idx.tsv" >>"$tmp/order"
done
"$bin" local-device-report "$tmp/order" | cmp - device/prefill.json
