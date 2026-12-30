#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for panel in questions holdout;do
    split=$panel
    if [[ $panel == questions ]];then split=development;fi
    jq -e --arg split "$split" --slurpfile base "../route-tails/$panel.json" \
        --slurpfile first "../gb206-replay/first-$panel.json" \
        --slurpfile second "../gb206-replay/second-$panel.json" \
        --slurpfile trial "${1:-.}/$panel.json" -f ../residual-rounding/compare.jq "../routed-batches/$panel-tokens.json"
done | jq -es 'if length==2 then . else error("missing split") end'
