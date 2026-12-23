#!/usr/bin/env bash
# Limit a freshly imported single-model deployment to its mandatory budget.
set -euo pipefail
host=${1:?muxrt executable}
dir=${2:?import directory}
file=$dir/deploy.json
pool=$("$host" resolve "$file" | jq -er '
    if (.plans|length)==1 then .compute_devices[.plans[0].compute[0]].pool_domain
    else error("expected one plan") end')
limit=$(jq -er '.targets.cuda |
    .max_sessions as $slots |
    if ($slots|type!="number" or .<1 or .!=floor) then error("invalid session count") else . end |
    [.resident_mib,.session_mib,.work_mib] | map(.["$device"]) |
    if all(.[];type=="number" and .>=0) then .[0] + .[1]*$slots + .[2] else error("missing CUDA budget") end' \
    "$dir/package/muxrt_model.json")
tmp=$(mktemp "$dir/.base.XXXXXXXX.json")
trap 'rm -f "$tmp"' EXIT
jq --arg pool "$pool" --argjson limit "$limit" '.memory_limits_mib={($pool):$limit}' "$file" >"$tmp"
"$host" resolve "$tmp" | jq -e '.plans[0].options.muxrt_resident_layout==null' >/dev/null
mv "$tmp" "$file"
echo "$limit"
