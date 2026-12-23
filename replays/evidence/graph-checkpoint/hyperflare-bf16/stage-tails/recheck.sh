#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT

for n in 2 4; do
    jq -e '.checkpoints.pt2==.checkpoints.onnx and (.checkpoints.pt2|length)==3' "manifest$n.json" >/dev/null
    gzip -dc "../block-policies/scalar$n.json.gz" >"$work/control"
    modes=(ffn mixer pt2 onnx)
    reference=ffn; if [[ $n == 4 ]]; then reference=mixer; fi
    for mode in "${modes[@]}"; do
        current=$work/$mode
        gzip -dc "$mode$n.json.gz" >"$current"
        jq -se -f ../../../../benchmarks/decoder_panel/validate-sequential.jq "$current" "$current" |
            jq -e '.local=={questions:[],timing_cases:[]}' >/dev/null
        if [[ $mode == pt2 || $mode == onnx ]]; then
            jq -se 'map(del(.first[].arrival_ns,.repeat[].arrival_ns))|unique|length==1' "$current" "$work/$reference" >/dev/null
        fi
        for peer in "../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json" "$work/control"; do
            jq -se -f ../direct-2b-4b/solo.jq "$current" "$peer"
        done | jq -cs --arg size "$n" --arg mode "$mode" '
            if length!=3 then error("missing comparison") end |
            {size:$size,mode:$mode,correct:.[0].local.forward,
             lost:([.[0:2][].lost[]]|unique),lost_control:.[2].lost,
             slower:[.[1].matches[]|select(.first_ok==false or .decode_ok==false)]}'
    done
done >"$work/summary"
diff -u summary.jsonl "$work/summary"
