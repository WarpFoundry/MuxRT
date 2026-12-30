#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report() {
    gzip -dc cycle.jsonl.gz |
        jq -es --arg profile development --arg schedule cycle -f ../reference-repeat/report.jq
    for split in questions holdout;do
        jq -e --slurpfile first "first-$split.json" --slurpfile second "second-$split.json" \
            -f ../reference-repeat/compare.jq "../routed-batches/$split-tokens.json"
    done
}
report | jq -s . | cmp - report.json
jq -e '.eligible_for_live_check and .missing_plain_graphs==[] and .unavailable_sampling=={}' preflight.json >/dev/null
jq -e 'length==19 and .decode1.a16_fused==40 and
    all(.[]; .a4_quantize==0 and .a4_gemm==0) and
    all(.["prefill128-no-mtp","prefill256-no-mtp","prefill512-no-mtp"]; .a16_fused>0)' graph-precision.json >/dev/null
jq -e --slurpfile original graph-precision.json '
    (map_values(del(.operands))==$original[0]) and
    ([.[].a16_fused]|add)==715 and
    all(.[] | select(.a16_fused>0);
        .operands.gather_to_fused_paths==.a16_fused and
        (.operands.calls_per_layer|length)==40 and
        (.operands.calls_per_layer|add)==.a16_fused and
        .operands.weight_arguments==[10,11,15] and
        .operands.direct_activation_scale_arguments==0) and
    (.decode1.operands.calls_per_layer==[range(40)|1]) and
    all(.["prefill128-no-mtp","prefill256-no-mtp","terminal_prefill512-no-mtp"];
        .operands.calls_per_layer==([range(39)|2]+[1])) and
    .["prefill512-no-mtp"].operands.calls_per_layer==([range(39)|2]+[0])' graph-operands.json >/dev/null
bash trace-operands.sh | cmp - trace-operands.tsv
awk 'NF!=8 || seen[$1,$2,$3,$4]++ || ($5!=($4=="decode"?600:79)) {bad=1}
     END {exit (bad || NR!=60)}' trace-operands.tsv
