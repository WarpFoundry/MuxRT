#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for panel in questions holdout;do
    split=$panel
    if [[ $panel == questions ]];then split=development;fi
    jq -e --arg split "$split" --slurpfile base "../tile-policy/$panel.json" \
        --slurpfile first "../reference-repeat/first-$panel.json" \
        --slurpfile second "../reference-repeat/second-$panel.json" \
        --slurpfile trial "${1:-.}/$panel.json" -f compare.jq "../routed-batches/$panel-tokens.json"
done | jq -es 'if length==2 then . else error("missing split") end'
