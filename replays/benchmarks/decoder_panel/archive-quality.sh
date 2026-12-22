#!/usr/bin/env bash
# Additional retention floor for different builds. Live repeats must still
# pass the separate equality checks in paired-graphs.sh and repeat-quality.sh.
set -euo pipefail
[[ $# -ge 4 ]] || { echo 'expected QUESTIONS SOURCE CURRENT_QUALITY ARCHIVE ...' >&2; exit 2; }
hash=$(sha256sum <"$1" | cut -d' ' -f1)
report=$(jq -es --argjson files "$#" --arg hash "$hash" --argjson archive true \
    -f "$(dirname "$0")/repeat-quality.jq" "$@")
printf '%s\n' "$report"
jq -e '.lost==[]' <<<"$report" >/dev/null
