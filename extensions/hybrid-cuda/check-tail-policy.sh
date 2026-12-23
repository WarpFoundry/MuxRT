#!/usr/bin/env bash
# Test the graph contract without running inference or rewriting the input.
set -euo pipefail
worker=$(realpath -e "${1:?gated-blocks worker}")
src=$(realpath -e "${2:?AxonMill checkpoint}")
descriptor=$(dirname "$worker")/plugin.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
ln -s "$src/model.safetensors" "$work/model.safetensors"
inspect() {
    "$worker" --inspect "$work" "$descriptor"
}
for mode in scalar matrix delta-matrix gqa-matrix ffn-matrix mixer-matrix legacy; do
    jq --arg mode "$mode" '.blocks[] |=
        if $mode=="legacy" then del(.prefill_tail)
        elif $mode=="ffn-matrix" or $mode=="mixer-matrix" then .prefill_tail=$mode
        elif $mode=="matrix" or $mode==(.kind+"-matrix") then .prefill_tail="matrix"
        else .prefill_tail="scalar" end' "$src/config.json" >"$work/config.json"
    inspect | jq -e --slurpfile config "$work/config.json" --arg mode "$mode" '
        .target.worker_options |
        if $mode=="legacy" then (has("prefill_tails")|not)
        else .prefill_tails==[$config[0].blocks[].prefill_tail] end' >/dev/null
done
for invalid in 'del(.blocks[0].prefill_tail)' '.blocks[0].prefill_tail="unknown"' \
               '.blocks[0].prefill_tail=false' '.blocks[0].prefill_tail=null'; do
    jq "(.blocks[].prefill_tail=\"scalar\") | $invalid" "$src/config.json" >"$work/config.json"
    if inspect >"$work/unexpected" 2>"$work/error"; then
        echo "accepted invalid policy $invalid" >&2
        exit 1
    fi
    grep -q 'prefill_tail' "$work/error"
done
echo "legacy and six policies accepted, four invalid policies rejected"
# The worker must never silently ignore a partially annotated graph.
for tails in false true; do
    jq --argjson tails "$tails" '.blocks[] |=
        (.rounding="graph" | if $tails then .prefill_tail="ffn-matrix" else del(.prefill_tail) end)' \
        "$src/config.json" >"$work/config.json"
    inspect | jq -e --argjson tails "$tails" '.target.worker_options |
        .rounding=="graph" and has("prefill_tails")==$tails' >/dev/null
done
for invalid in 'del(.blocks[0].rounding)' '.blocks[0].rounding="native"' \
               '.blocks[-1].rounding=false' '.blocks[-1].rounding=null'; do
    jq "(.blocks[].rounding=\"graph\") | $invalid" "$src/config.json" >"$work/config.json"
    if inspect >"$work/unexpected" 2>"$work/error"; then
        echo "accepted invalid rounding $invalid" >&2
        exit 1
    fi
    grep -q 'rounding' "$work/error"
done
echo "graph rounding checked with and without tail settings"
