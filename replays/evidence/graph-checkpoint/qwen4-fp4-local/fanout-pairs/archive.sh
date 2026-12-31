#!/usr/bin/env bash
# Convert a completed local run into the gb206-replay layout.
set -euo pipefail
raw=$(realpath -e "${1:?run root}")
out=${2:?fresh destination}
mkdir "$out"
redact(){ sed -E 's/GPU-[a-fA-F0-9-]{36}/GPU-0/g'; }
jq -S '.data[0] | del(.created,.permission[].created,.permission[].id)' "$raw/pairs/1/model" >"$out/model.json"
for mode in pairs device;do
    src="$raw/$mode"
    dest="$out/$mode"
    mkdir "$dest"
    for idx in {0..9};do
        arm="$src/$idx"
        test "$(wc -l <"$arm/rows")" -eq 9
        if [[ -f "$arm/snapshot" ]];then
            jq -S '.data[0] | del(.created,.permission[].created,.permission[].id)' "$arm/model"|cmp - "$out/model.json"
            jq -ce . "$arm/snapshot" >>"$dest/snapshots.jsonl"
            grep -E '^\[    OK    \] (Verify core|Verify stored data|Prepare execution|Prepare embedding tables|Plan cache|Prepare async transfers|Startup complete|Shut down server)\.|^Scheduler graph costs restored:' "$arm/log" >>"$dest/startup.txt"
        fi
        if [[ "$mode" == device ]];then
            IFS=$'\t' read -r rows tsv < <(sed -n "$((idx+1))p" "$src/order")
            [[ $rows == "$arm/rows" && $tsv == "$arm/"*.tsv ]]
            xz -3c "$tsv" >"$dest/0$idx.tsv.xz"
        fi
    done
    cat "$src"/{0..9}/rows|cmp - "$src/rows"
    redact <"$src/rows" |gzip -n -9c >"$dest/jsonl.gz"
    cat "$src"/{0..9}/resources|redact|gzip -n -9c >"$dest/resources.gz"
    gzip -dc "$dest/resources.gz" |jq -s 'group_by(.root)|map({start:.[0].mono_ns,samples:length,missing:map(select(.rss==null))|length,
        rss:map(.rss)|max,swap:map(.swap)|max,vram:map(.vram)|max})|sort_by(.start)' >"$dest/resources.json"
    gzip -dc "$dest/resources.gz" |jq -es --slurpfile rows <(gzip -dc "$dest/jsonl.gz") -f "$(dirname "$0")/resource-windows.jq" >"$dest/windows.json"
    cp "$src/report.json" "$dest/"
done
cp "$raw/device/prefill.json" "$out/device/"
