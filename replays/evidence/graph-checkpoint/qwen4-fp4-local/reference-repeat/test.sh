#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash check.sh | jq -s . | cmp - report.json
reject() {
    if "$@" >/dev/null 2>&1;then echo "accepted invalid evidence" >&2;exit 1;fi
}
tmp=$(mktemp)
trap 'unlink "$tmp"' EXIT
for mutation in 'del(.[0])' '.[0].ms=0' '.[0].drafts=1' '.[0].cache=1' \
                '.[0].pred="token_id:248320"' '.[0].score=-999' '.[0].top={}' \
                '.[0].top["token_id:248319"]=1' 'reverse';do
    gzip -dc dev8.jsonl.gz | jq -cs "$mutation | .[]" >"$tmp"
    reject jq -es --arg profile development --arg schedule cycle -f report.jq "$tmp"
done
for mutation in 'reverse' 'del(.[1])' '.[0][1]=248320' '.[0][1]=0.5' '.[0]=.[1]';do
    jq "$mutation" first-questions.json >"$tmp"
    reject jq -e --slurpfile first "$tmp" --slurpfile second second-questions.json \
        -f compare.jq ../routed-batches/questions-tokens.json
done
