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
