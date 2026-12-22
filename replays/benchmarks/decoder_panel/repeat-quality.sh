#!/usr/bin/env bash
# Check complete independent greedy captures across process restarts.
set -euo pipefail
[[ $# -ge 4 ]] || { echo 'expected QUESTIONS SOURCE CURRENT_QUALITY PRIOR_QUALITY ...' >&2; exit 2; }
hash=$(sha256sum <"$1" | cut -d' ' -f1)
report=$(jq -es --argjson files "$#" --arg hash "$hash" --argjson archive false \
    -f "$(dirname "$0")/repeat-quality.jq" "$@")
printf '%s\n' "$report"
jq -e '.lost==[] and .unstable_peer==[] and .unstable_local==[]' <<<"$report" >/dev/null
