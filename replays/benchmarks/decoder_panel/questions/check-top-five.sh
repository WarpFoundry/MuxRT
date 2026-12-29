#!/usr/bin/env bash
# Use a local frozen panel and real candidate capture. Do not archive raw answers.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected PANEL.json FLARE_PROBE.jsonl MUXRT_RANKED.jsonl' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
bash "$here/compare-top-five.sh" "$@" >"$tmp/clean"
for change in 'del(.top)' '.top[4]=.top[3]' '.top[2].token_id=248320' \
    '.top[2].logprob=null' '.top[0].logprob=1' '.top|=reverse' \
    '.top[0].token_id=((.top[0].token_id+1)%248320)|.top|=sort_by(-.logprob,.token_id)' '.input_ids[0]+=1'; do
    jq -c "if input_line_number==1 then $change else . end" "$3" >"$tmp/bad"
    if bash "$here/compare-top-five.sh" "$1" "$2" "$tmp/bad" >"$tmp/out" 2>"$tmp/log";then
        echo "accepted malformed capture $change" >&2
        exit 1
    fi
done
cat "$tmp/clean"
