#!/usr/bin/env bash
# Run on one free SM120 GPU with space for the largest offered view.
set -euo pipefail
host=$(realpath -e "${1:?installed muxrt}")
src=$(realpath -e "${2:?local checkpoint}")
panel=$(realpath -e "${3:?timing samples}")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
"$host" import "$src" "$work/model" --context-tokens 1024 --max-sessions 1 >&2
cd "$work/model"
model=$(jq -er '.model' package/muxrt_model.json)
pool=$("$host" resolve deploy.json | jq -er '.compute_devices[.plans[0].compute[0]].pool_domain')
jq -ec --arg model "$model" '.samples[6:9] | to_entries[] |
    {model:$model,id:(.key|tostring),task:"generate",
     input:{input_ids:.value.prompt,max_new_tokens:16}}' "$panel" >requests
jq -er '.targets|first(.[]) |
    .worker_options.muxrt_resident_layouts as $tiers |
    if ($tiers|length)<2 then error("need multiple layout tiers") else
      (.resident_mib["$device"]+.session_mib["$device"]+.work_mib["$device"]) as $base |
      ({"id":"base","extra_mib":0},$tiers[0],$tiers[-1]) |
      [.id,($base+.extra_mib),.extra_mib]|@tsv end' package/muxrt_model.json >cases
while read -r id limit extra; do
    jq --arg pool "$pool" --argjson limit "$limit" \
        '.memory_limits_mib={($pool):$limit}' deploy.json >limited.json
    "$host" resolve limited.json >resolved.json
    actual=$(jq -er '.plans[0].options.muxrt_resident_layout // "base"' resolved.json)
    [[ "$id" == "$actual" ]] || { echo "expected $id but selected $actual" >&2; exit 1; }
    "$host" stream limited.json --reuse <requests >responses
    jq -es 'if length==3 and all(.[];(.ok.token_ids|length)==16)
        then map(.ok.token_ids) else error("missing tokens") end' responses >ids
    if [[ "$id" == base ]]; then cp ids reference; else cmp ids reference; fi
    echo "$id: $extra MiB extra, 48 matching IDs"
done <cases
