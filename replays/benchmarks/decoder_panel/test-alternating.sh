#!/usr/bin/env bash
# Synthetic references exercise the verdict only. Never use these for publication.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$here/../../evidence/graph-checkpoint/hyperflare-bf16
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
cp "$base"/rounding-pairs/pair2/build.json .
cp "$base"/paired-2b/full/weights.json .
for k in pt2 onnx; do
    mkdir "$k"
    gzip -dc "$base/rounding-pairs/pair2/$k.json.gz" >"$k.json"
    cp "$base/rebuilt-cores/2/peer.identity" "$k/"
    jq '(.first[],.repeat[]).arrival_ns |= map(.+10000000)' "$k.json" >"$k/peer.json"
done
expect() {
    local rc=0
    bash "$here/check-alternating.sh" "${@:2}" "$work" >report || rc=$?
    [[ $rc == "$1" ]] || { echo "got $rc expected $1" >&2; exit 1; }
    if [[ $rc == 2 ]]; then test ! -s report; fi
}
expect 2 --holdout
expect 0
jq -e '.pass and .checks_passed==24' report >/dev/null
cp onnx/peer.json original
jq '.rows[0].reverse_score-=0.01' original >onnx/peer.json
expect 1
jq -e '(.peer.pass|not) and .checks_passed==24' report >/dev/null
jq '(.first[],.repeat[]).arrival_ns |= map(.-10000001)' original >onnx/peer.json
expect 1
jq -e '.checks_passed==18 and .peer.pass' report >/dev/null
jq '(.rows[]|select(.token!=.answer)) |= (.token=.answer | .reverse=.answer)' original >onnx/peer.json
expect 1
jq -e '.onnx.lost|length>0' report >/dev/null
cp pt2/peer.json onnx/peer.json
expect 2
cp original onnx/peer.json
echo changed >>onnx/peer.identity
expect 2
cp pt2/peer.identity onnx/peer.identity
echo ' ' >>pt2.json
expect 2
gzip -dc "$base/rounding-pairs/pair2/pt2.json.gz" >pt2.json
for k in pt2 onnx; do
    sed -i 's/"draft_tokens":0/"draft_tokens":1/' "$k/peer.identity"
done
expect 2
for k in pt2 onnx; do cp "$base/rebuilt-cores/2/peer.identity" "$k/"; done
jq '.graph_sha256=("0"*64)' weights.json >bad && mv bad weights.json
expect 2

cp "$base"/holdout-5ea78f6a/2/build.json .
cp "$base"/paired-2b/full/weights.json .
for k in pt2 onnx; do
    gzip -dc "$base/holdout-5ea78f6a/2/$k.json.gz" >"$k.json"
    jq '(.first[],.repeat[]).arrival_ns |= map(.+10000000)' "$k.json" >"$k/peer.json"
done
expect 2
expect 0 --holdout
