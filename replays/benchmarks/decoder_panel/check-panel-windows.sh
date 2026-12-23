#!/usr/bin/env bash
# Replay real prompts with different prefill limits and verify actual progress.
set -euo pipefail
host=${1:?host}
deployment=${2:?deployment}
questions=${3:?questions}
[[ $# -ge 3 && $# -le 5 ]] || exit 2
count=${4:-1}
[[ $count == 1 || $count == 3 ]] || exit 2
model=$(jq -er .model "$deployment/package/muxrt_model.json")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -ce --argjson count "$count" --arg model "$model" '
    .rows[] | . as $row | (512,256,127) as $cap |
    {id:"\($row.id)-\($cap)",model:$model,task:"generate",trace:true,
     input:{input_ids:.tokens,prefill_chunk:$cap,max_new_tokens:$count,
            return_logprobs:true,temperature:0,top_k:1}}' "$questions" |
    PATH=$(dirname "$host") "$host" stream "$deployment/deploy.json" --reuse >"$work/raw"
jq -es --slurpfile panel "$questions" --argjson count "$count" \
    -f "$(dirname "$0")/panel-windows.jq" "$work/raw" >"$work/report"
if [[ $# == 5 ]]; then
    (set -C; gzip -n -c "$work/raw" >"$5")
fi
cat "$work/report"
jq -e '.changed==[]' "$work/report" >/dev/null
