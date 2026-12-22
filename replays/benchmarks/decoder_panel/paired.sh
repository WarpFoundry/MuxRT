#!/usr/bin/env bash
set -euo pipefail
[[ $# == 5 ]] || { echo 'expected PROMPTS LABELS FIRST REPEAT QUALITY' >&2; exit 2; }
report=$(jq -es --arg prompt_sha "$(sha256sum "$1"|cut -d' ' -f1)" \
    --arg quality_sha "$(sha256sum "$2"|cut -d' ' -f1)" \
    -f "$(dirname "$0")/paired.jq" "$@")
printf '%s\n' "$report"
jq -e '.timing_ok and .quality_ok' <<<"$report" >/dev/null
