#!/usr/bin/env bash
# Recompute paired scores and timing medians from redacted results.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
cd "$here"
bench=../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
host=$(awk '$2=="bin/muxrt"{print $1}' build.sha256)
test "${#host}" = 64
names=(SmolLM2-135M-Instruct SmolLM2-1.7B-Instruct Qwen3-0.6B Qwen3-4B Qwen3.5-0.8B Qwen3.5-4B Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct)
for n in "${names[@]}";do
    x="candidate/$n"
    jq -es --arg model "$n" -f "$bench/matrix.jq" "$x"/{first,repeat,quality,peer,device}.json "$x"/context-*.json >"$work/replay"
    cmp "$work/replay" "$x/summary.json"
    test "$(jq -er .host "$work/replay")" = "$host"
    case "$n" in
        Qwen3.5-*) profile=hybrid;;
        Qwen3-*) profile=qk-norm;;
        *) profile=plain;;
    esac
    grep -Fx "$(jq -er .worker "$work/replay")  plugins/$profile/worker" build.sha256 >/dev/null
    if [[ $n != Llama-* ]];then
        cmp "$x/checkpoint.sha256" "stock/$n/checkpoint.sha256"
        jq -es '.[0].answers==.[1].answers and .[0].panel_sha256==.[1].panel_sha256' \
            "$x/quality.json" "stock/$n/quality.json" >/dev/null
        jq -es 'map([.samples[].ids])|unique|length==1' "$x"/{first,repeat}.json "stock/$n"/{first,repeat}.json >/dev/null
    fi
    if [[ $n == Qwen3.5-* ]];then
        size=4
        if [[ $n == Qwen3.5-0.8B ]];then size=08;fi
        jq -es '.[0].panel_sha256==.[1].source_sha256 and (map([.answers[]|[.id,.token]])|unique|length==1)' \
            "../hyperflare-bf16/local-0.2.0/report-$size.quality" "$x/quality.json" >/dev/null
    fi
    jq -cr '[.model,.quality.native,.quality.peer,(.quality.peer_only|length),(.context|map(.capacity))]' "$work/replay"
done
jq -es 'map(.timing_sha256)|unique|length==1' candidate/*/peer.json >/dev/null
jq -es 'map(.source_sha256)|unique|length==1' candidate/*/device.json >/dev/null
