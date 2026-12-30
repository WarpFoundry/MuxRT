#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/usage" "$tmp/report"; rmdir "$tmp"' EXIT
gzip -dc usage.jsonl.gz >"$tmp/usage"
gzip -dc trace.jsonl.gz | jq -es --slurpfile usage "$tmp/usage" \
    --slurpfile catalog ../gb206-replay/graph-operands.json -f check.jq >"$tmp/report"
diff -u report.json "$tmp/report"
