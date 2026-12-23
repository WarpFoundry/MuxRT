#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
client=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    jq -e '.checkpoints.pt2==.checkpoints.onnx and (.checkpoints.pt2|length)==3' "manifest$n.json" >/dev/null
    gzip -dc "../whole-prefill/local$n.json.gz" >"$work/old"
    original="../tied-allocation/local$n.json"
    for mode in scalar matrix delta onnx gqa-matrix; do
        file="$work/$mode"
        gzip -dc "$mode$n.json.gz" >"$file"
        jq -se -f "$client/validate-sequential.jq" "$file" "$file" |
            jq -e '.local=={questions:[],timing_cases:[]}' >/dev/null
        previous=
        case $mode in
            scalar) previous=$original ;;
            matrix) previous="$work/old" ;;
            onnx) previous="$work/delta" ;;
        esac
        if [[ -n $previous ]]; then
            jq -se 'length==2 and (map(del(.first[].arrival_ns,.repeat[].arrival_ns))|unique|length)==1' \
                "$file" "$previous" >/dev/null
        fi
        for peer in "../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json" "$original"; do
            jq -se -f ../direct-2b-4b/solo.jq "$file" "$peer"
        done | jq -cs --arg size "$n" --arg mode "$mode" '
            if length!=3 then error("missing comparison") end |
            {size:$size,mode:$mode,correct:.[0].local.forward,
             lost:([.[0:2][].lost[]]|unique),lost_vs_scalar:.[2].lost,
             timing_misses:[.[1].matches[]|select(.first_ok==false or .decode_ok==false)]}'
    done
done >"$work/summary"
diff -u summary.jsonl "$work/summary"
