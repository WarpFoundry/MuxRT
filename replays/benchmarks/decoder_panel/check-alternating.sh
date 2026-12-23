#!/usr/bin/env bash
# Process-level comparison only. Per-request alternation and history are separate.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
ref=$here/../../evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b
source "$here/panel-hash.sh"
panel=--development
if [[ ${1:-} == --holdout || ${1:-} == --development ]]; then panel=$1; shift; fi
[[ $# == 1 ]] || exit 2
cd "${1:?paired capture directory}" || exit 2
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cmp -s pt2/peer.identity onnx/peer.identity || exit 2
grep '  flare$' "$ref/versions.sha256" | sed 's/  flare$/  peer/' | cmp -s - <(head -1 pt2/peer.identity) || exit 2
[[ $(wc -l <pt2/peer.identity) == 3 ]] || exit 2
sed -n '2p' pt2/peer.identity | grep -Eq '^[0-9a-f]{64}  arguments$' || exit 2
tail -1 pt2/peer.identity | jq -e '.=={max_concurrency:1,kv_limit:1024,kv_extend:false,
    draft_tokens:0,prefix_memory:0,prefix_disk:0}' >/dev/null || exit 2
jq -se 'def digest: type=="string" and test("^[a-f0-9]{64}$");
    length==2 and (.[1].graph_sha256|digest) and all(.[1].shard_sha256[];digest) and .[0].checkpoints.pt2==.[0].checkpoints.onnx and
    .[0].checkpoints.pt2["model.safetensors"]==.[1].graph_sha256 and
    (.[1].matched_bytes|type=="number" and .>0) and (.[1].shard_sha256|type=="object" and length>0)' build.json weights.json >/dev/null || exit 2
restarts() {
    local rc=0
    bash "$here/check-restarts.sh" "$@" || rc=$?
    [[ $rc -le 1 ]] || exit 2
}
# Reusing a capture as its own restart can otherwise produce perfect parity.
jq -se 'length==4 and (map([(.first,.repeat)[]|.arrival_ns])|unique|length)==4' \
    pt2.json onnx.json pt2/peer.json onnx/peer.json >/dev/null || exit 2
restarts pt2.json onnx.json >"$work/local"
restarts pt2/peer.json onnx/peer.json >"$work/peer"
for k in pt2 onnx; do
    [[ $(sha256sum <"$k.json"|cut -d' ' -f1) == "$(jq -er --arg k "$k" '.captures[$k]' build.json)" ]] || exit 2
    sha256sum <"$k/peer.json" | cut -d' ' -f1 >"$work/$k.digest"
    jq -e --arg t "$(awk '$2=="samples.json"{print $1}' "$ref/panels.sha256")" \
        --arg q "$(panel_hash "$panel" "$ref")" \
        --slurpfile build build.json '.timing_sha==$t and .quality_sha==$q and
        .tokenizer==$build[0].checkpoints.pt2["tokenizer.json"]' "$k.json" >/dev/null || exit 2
    jq -se -f "$ref/solo.jq" "$k.json" "$k/peer.json" >"$work/$k" || exit 2
done
report=$(jq -se --arg pt2 "$(cat "$work/pt2.digest")" --arg onnx "$(cat "$work/onnx.digest")" '
    if length!=4 then error("incomplete comparison") else . end |
    {reference_sha256:{pt2:$pt2,onnx:$onnx},local:.[0],peer:.[1],pt2:.[2],onnx:.[3]} |
    .checks_passed=([(.pt2,.onnx).matches[]|.first_ok,.decode_ok|select(.)]|length) |
    .pass=(.local.pass and .peer.pass and .checks_passed==24 and .pt2.lost==[] and .onnx.lost==[])
' "$work"/{local,peer,pt2,onnx}) || exit 2
printf '%s\n' "$report"
jq -e .pass <<<"$report" >/dev/null
