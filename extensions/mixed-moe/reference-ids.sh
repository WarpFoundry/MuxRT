# Sourced by the installed cancellation and length checks after setting dep and evidence.
# The first three warmups are the same prompts as samples 0..2 in the speed panel.
expected=$evidence/qwen4-fp4-local/lengths.json
if jq -e '.compute_mode=="experimental-matrix"' "$dep/package/plugin.json" >/dev/null; then
    expected=$(dirname "${BASH_SOURCE[0]}")/matrix/lengths.json
    jq -e --slurpfile plan "$evidence/qwen4-fp4-local/pinned-preload/plan.json" '
        .source_sha256==$plan[0].source_sha256 and .execution==($plan[0]|del(.source_sha256))
    ' "$dep/package/plugin.json" >/dev/null
    gzip -dc "$evidence/qwen4-fp4-local/mixer-schedule/service.jsonl.gz" |
        jq -es --slurpfile ref "$expected" --slurpfile src "$panel" '
            length==45 and ([.[:3][].result.ids]==$ref[0]) and
            ([.[:3][].prompt]==[$src[0].samples[:3][].prompt]) and
            all(.[:3][]; .warmup and (.result.ids|length)==16)' >/dev/null
    return
fi
if jq -e '.execution.routing.prefill_activation=="nvfp4_except_last_layer"' "$dep/package/plugin.json" >/dev/null;then
    jq -e '.execution.state=={"linear_attention":"fp32","full_attention":"float8_e4m3fn","kv_scale":1}' \
        "$dep/package/plugin.json" >/dev/null
    expected=$evidence/qwen4-fp4-local/a4-lengths.json
    gzip -dc "$evidence/qwen4-fp4-local/a4-speed.jsonl.gz" | jq -es --slurpfile ref "$expected" --slurpfile src "$panel" '
        length==9 and ([.[:3][].result.ids]==$ref[0]) and
        ([.[:3][].prompt]==[$src[0].samples[:3][].prompt]) and
        all(.[:3][]; .warmup and (.result.ids|length)==16)' >/dev/null
fi
