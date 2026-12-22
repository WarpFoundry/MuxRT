#!/usr/bin/env bash
# Diagnose reference variation. Preserve the archive gate exit status.
set -euo pipefail
[[ $# -ge 4 ]] || { echo 'expected QUESTIONS SOURCE CURRENT_QUALITY ARCHIVE ...' >&2; exit 2; }
hash=$(sha256sum <"$1" | cut -d' ' -f1)
report=$(jq -es --argjson files "$#" --arg hash "$hash" --argjson archive true --argjson profile true \
    -f "$(dirname "$0")/repeat-quality.jq" "$@")
printf '%s\n' "$report"
jq -e '.overall.lost==[]' <<<"$report" >/dev/null
