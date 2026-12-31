#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected PLUGINS CHECKPOINT' >&2; exit 2; }
dir=$1/mixed-moe
plan=$dir/plugin.json
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
# A valid plan with an absent, foreign or malformed arithmetic policy must
# fail before loading weights. Default builds intentionally omit the field.
for change in '.compute_mode="uniform-matrix"' 'del(.compute_mode)' '.compute_mode="experimental-matrix"' \
    '.compute_mode="experimental-gate-replay"' '.compute_mode=null' '.compute_mode=123'; do
    jq "$change" "$plan" >"$tmp/other"
    if jq -e --slurpfile src "$plan" '.==$src[0]' "$tmp/other" >/dev/null; then continue; fi
    if "$dir/worker" --inspect "$2" "$tmp/other" >"$tmp/out" 2>"$tmp/log"; then
        echo "accepted mismatched compute mode $change" >&2
        exit 1
    fi
    grep -Fq 'worker compute mode mismatch' "$tmp/log"
done
for change in '.execution.graph[0][1]="unknown"' '.execution.allocation.expert_slots=0' \
    '.execution.allocation.host_mib-=1' '.execution.allocation.host_expert_slots=10241' \
    '.execution.allocation.input_cache_bytes=0' '.execution.allocation.input_cache_bytes=-1' \
    '.execution.allocation.input_cache_bytes=1.5' '.execution.allocation.input_cache_bytes=true' \
    '.execution.allocation|=(.host_mib-=(((.input_cache_bytes//0)/1048576)|ceil)|.input_cache_bytes=1|.host_mib+=1)' \
    '.execution.allocation.pinned_expert_slots=-1' '.execution.allocation.pinned_expert_slots=true' \
    '.execution.allocation.pinned_expert_slots=1.0' '.execution.allocation.pinned_expert_slots=10241' \
    '.execution.allocation.pinned_expert_slots=((.execution.allocation.host_expert_slots // 0)+1)' \
    '.execution.allocation.fixed_per_layer=256' '.execution.allocation.fixed_per_layer=1.0' \
    '.execution.allocation|=(.fixed_per_layer=255|.host_expert_slots=40|.host_mib=836)' \
    '.execution.allocation.device_mib-=1' '.execution.allocation.chunk=513' \
    '.execution.allocation.chunk=(if .execution.allocation.chunk>32 then 32 else 512 end)' \
    '.execution.routing.preload_experts=1' '.execution.routing.preload_experts=false' \
    '.execution.routing|=(del(.fixed_order)|.preload_experts=true)' \
    '.execution.routing.fixed_order="unknown"' '.execution.routing.fixed_order=0' \
    '.execution.routing.fixed_order="first-route"|.execution.allocation|=(del(.fixed_per_layer,.host_expert_slots)|.host_mib=768)' \
    '.execution.routing.prefill_activation="fp8"' '.execution.routing.decode_activation="nvfp4"' \
    '.execution.state.kv_scale=0.5' '.execution.state={"linear_attention":"fp32","full_attention":"float8_e4m3fn"}' \
    '.execution.state.full_attention="fp16"' '.execution.routing.top_k=7'; do
    jq "$change" "$plan" >"$tmp/bad"
    if "$dir/worker" --inspect "$2" "$tmp/bad" >"$tmp/out" 2>"$tmp/log"; then
        echo "accepted invalid plan $change" >&2
        exit 1
    fi
    grep -Eq 'expert preloading requires first-route placement|unsupported mixed text plan|invalid mixed allocation|inconsistent mixed memory budget|inconsistent mixed layout: input cache allocation' "$tmp/log"
done
"$dir/worker" --inspect "$2" "$plan" | jq -e --slurpfile cfg "$plan" '
    $cfg[0].execution.allocation as $a | .target |
    select(.chunk==$a.chunk and .resident_mib["cpu:0"]==$a.host_mib and
        (.resident_mib["$device"]+.work_mib["$device"]+.session_mib["$device"])==$a.device_mib)'
