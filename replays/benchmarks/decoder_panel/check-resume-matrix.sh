#!/usr/bin/env bash
# Validate each imported deployment separately and release its cache on exit.
set -euo pipefail
host=$(realpath -e "${1:?installed muxrt}")
out=${2:?new output directory}
shift 2
mkdir "$out"
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
scored=()
count=0
for deploy in "$@"; do
    if [[ "$deploy" == --scores ]]; then scored=(--scores); continue; fi
    export MUXRT_CACHE="$work/cache"
    count=$((count+1))
    echo "Checking $deploy" >&2
    bash "$here/check-resume.sh" "$host" "$deploy" "${scored[@]}" >"$out/$count.json"
    find "$work/cache" -depth -delete
done
((count>0))
jq -es 'if (map(.model)|unique|length)!=length then error("duplicate model") else
   map({model,scored,positions:([.samples[].resumed.token_ids|length]|add)}) end' "$out"/*.json
