#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ref=../../evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
expect() {
    local code=0
    bash check-sequential.sh "$2" >"$work/result" || code=$?
    [[ $code == "$1" ]] || { echo "expected $1, got $code" >&2; exit 1; }
}
expect 1 "$ref"
jq -e '(.pass==false) and ([.models[].lost|length]==[2,4]) and
    ([.models[].misses|length]==[2,6])' "$work/result" >/dev/null
for size in 2 4; do cp "$ref/peer$size.json" "$work/local$size.json"; done
expect 0 "$work"
jq '(.rows[] | select(.answer==.token)) |= (.token+=1 | .reverse=.token)' "$ref/peer4.json" >"$work/local4.json"
expect 1 "$work"
jq -e '.models[0].pass and (.models[1].lost|length)==189 and (.models[1].misses|length)==0' "$work/result" >/dev/null
jq '.repeat[].arrival_ns[15] += 1000000' "$ref/peer4.json" >"$work/local4.json"
expect 1 "$work"
jq -e '.models[0].pass and (.models[1].misses|length)==3' "$work/result" >/dev/null
for mutation in '.rows[1].id=.rows[0].id' '.first[0].arrival_ns[0]=0' \
    '.repeat[0].ids[0]+=1' '.quality_sha="other"' '.rows[0].score=null' \
    '.rows[0].reverse+=1' '.after[0]=1' '.repeat|=.[1:]'; do
    jq "$mutation" "$ref/peer4.json" >"$work/local4.json"
    expect 2 "$work" 2>"$work/error"
done
