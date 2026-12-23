#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=../../evidence/graph-checkpoint
panel=$base/hyperflare-baseline/samples.json
local=$base/hyperflare-bf16/direct-2b-4b/local2.json
paired=$base/hyperflare-bf16/fused-release/run-4/paired/pt2/first.json
check() {
    jq -e --arg sha "$(sha256sum "$panel" | cut -d' ' -f1)" --arg round "$1" \
        --slurpfile panel "$panel" -f stage-input.jq >/dev/null
}
check '' <"$paired"
for round in first repeat; do
    check "$round" <"$local"
done
for change in '.timing_sha=""' '.tokenizer=""' '.after[0]=1' '.repeat[0].ids[0]=-1' \
    '.first[3].arrival_ns[1]=0' '.first[0].token_logprobs=[]'; do
    if jq "$change" "$local" | check first 2>/dev/null; then
        echo "accepted invalid input $change" >&2
        exit 1
    fi
done
if check '' <"$local" 2>/dev/null || check first <"$paired" 2>/dev/null; then
    exit 1
fi
