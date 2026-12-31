#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report(){
    jq -es --slurpfile plan ../input-cache/inputs.json \
        --slurpfile control <(gzip -dc ../aligned-prefill/control.jsonl.gz) -f report.jq
}
gzip -dc results.jsonl.gz | report |cmp - report.json
if gzip -dc results.jsonl.gz | jq -c 'del(.host_restores)' | report &>/dev/null; then exit 1; fi
if gzip -dc results.jsonl.gz | jq -c '.host_restores.decode=1' | report &>/dev/null; then exit 1; fi
