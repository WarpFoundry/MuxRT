#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in channel route fan joint span fit;do
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm-five.jsonl.gz") |
        cmp - "$arm-five.json"
    jq -ne --arg arm "$arm" --slurpfile old <(gzip -dc ../causal-tiles/causal-five.jsonl.gz) \
        --slurpfile new <(gzip -dc "$arm-five.jsonl.gz") '
        def outputs: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        if ($new|length)==45 and all($new[]; (.result.ids|length)==16 and
           (.result.token_logprobs|length)==16) and ($new|outputs)==($old|outputs)
        then {worker:$arm, prefill_ms:($new|map(select(.warmup==false))|group_by(.prompt|length)|
           map(map(.result.device_prefill_ns/1e6)|sort|.[2]))}
        else error("mismatched sequence or scores") end'
done
jq -e --slurpfile compact ../compact-residency/plan.json --slurpfile wide ../placement-trials/broad-plan.json '
    .allocation.chunk==256 and .allocation.host_mib==7316 and .allocation.device_mib<=14848 and
    del(.allocation)==($compact[0]|del(.allocation)) and del(.allocation)==($wide[0]|del(.allocation))
' fit-plan.json
test "$(grep -Ec "^[0-9a-f]{64}  joint-deploy/package/worker$" binaries.sha256)" -eq 1
for arm in joint fit span; do
    test "$(awk -v path="$arm-deploy/package/worker" '$2==path{print $1}' binaries.sha256)" = \
         "$(awk '$2=="joint-deploy/package/worker"{print $1}' binaries.sha256)"
    case $arm in joint) chunk=24 ;; fit) chunk=256 ;; span) chunk=512 ;; esac
    gzip -dc "$arm-five.jsonl.gz" |jq -se --argjson chunk "$chunk" '
        all(.[]; (.result.trace|length)==15+((.prompt|length)/$chunk|ceil))'
done
jq -e --arg worker "$(awk '/span-deploy/{print $1}' binaries.sha256)" \
    --slurpfile old ../causal-tiles/accuracy.json '
    .worker_sha256==$worker and del(.worker_sha256)==($old[0]|del(.worker_sha256))
    and (.panels|length)==2 and all(.panels[]; .unchanged==384 and .control==.candidate)' accuracy.json
