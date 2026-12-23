#!/usr/bin/env bash
# Exercise both rounding modes and all canonical block schedules without a GPU.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cp ../../evidence/graph-checkpoint/hyperflare-bf16/graph-rounding/manifest4.json "$work/original"
count=0
for delta in scalar matrix mixer-matrix ffn-matrix; do
    for gqa in scalar matrix mixer-matrix ffn-matrix; do
        case "$delta/$gqa" in
            matrix/scalar) mode=delta-matrix ;;
            scalar/matrix) mode=gqa-matrix ;;
            *) mode=delta=$delta,gqa=$gqa; if [[ $delta == "$gqa" ]]; then mode=$delta; fi ;;
        esac
        for rounding in native graph; do
            jq --arg mode "$mode" --arg rounding "$rounding" \
                '.execution={prefill_tail:$mode,rounding:$rounding}' "$work/original" >"$work/build"
            jq -n --arg d "$delta" --arg g "$gqa" --arg r "$rounding" '
                {model_type:"muxrt_blocks_v1",blocks:[{kind:"gqa",prefill_tail:$g},{kind:"delta",prefill_tail:$d}]} |
                if $r=="graph" then .blocks[].rounding=$r else . end' >"$work/config"
            jq -se -f graph-schedule.jq "$work/build" "$work/config" |
                jq -e --arg d "$delta" --arg g "$gqa" --arg r "$rounding" '
                 .prefill_tails==[$g,$d] and .rounding==(if $r=="graph" then $r else null end)' >/dev/null
            ((++count))
        done
    done
done
[[ $count == 32 ]]
for change in '.[0].execution.prefill_tail="delta=ffn-matrix,gqa=ffn-matrix"' \
    '.[0].execution.rounding="native"' 'del(.[1].blocks[0].rounding)' \
    '.[1].blocks[1].prefill_tail="matrix"' '.[1].blocks=[]' \
    '.[0].checkpoints.pt2["model.safetensors"]="b"*64' 'del(.[0].exports)' \
    '.[1].blocks[0].kind="unknown"'; do
    jq -s "$change | .[]" "$work/build" "$work/config" >"$work/bad"
    if jq -se -f graph-schedule.jq "$work/bad" >/dev/null 2>&1; then
        echo "accepted invalid schedule $change" >&2
        exit 1
    fi
done
# Installation can exercise defaults, but such reports cannot qualify timings.
for mode in native graph; do
    jq -s --arg mode "$mode" '
        del(.[1].blocks[].prefill_tail) |
        if $mode=="native" then del(.[0].execution,.[1].blocks[].rounding)
        else .[0].execution.prefill_tail=null end | .[]' "$work/build" "$work/config" >"$work/default"
    jq -se --argjson install true -f graph-schedule.jq "$work/default" |
        jq -e --arg mode "$mode" '.prefill_tails==null and
            .rounding==(if $mode=="graph" then "graph" else null end)' >/dev/null
    if jq -se -f graph-schedule.jq "$work/default" >/dev/null 2>&1; then exit 1; fi
    for change in '.[1].blocks[1].prefill_tail="matrix"' '.[1].blocks[0].rounding="native"' '.[0].execution=null'; do
        jq -s "$change | .[]" "$work/default" >"$work/bad"
        if jq -se --argjson install true -f graph-schedule.jq "$work/bad" >/dev/null 2>&1; then
            echo "accepted invalid default $change" >&2
            exit 1
        fi
    done
done
