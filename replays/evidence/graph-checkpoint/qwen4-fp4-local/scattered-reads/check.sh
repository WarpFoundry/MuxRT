#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../route-tails/experts.json
test "$(awk '$2~/package\/plugin.json$/{print $1}' binaries.sha256|sort -u|wc -l)" = 1
for arm in base{1..8} lane{1..4} gather{1..4};do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
bash report.sh | cmp - report.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="gather/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
for dir in pairs device;do
    gzip -dc "$dir/jsonl.gz" | jq -es --slurpfile control <(gzip -dc gather1.jsonl.gz) '
        def replay: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        (map(select(.engine=="muxrt"))|replay)==($control|replay)' >/dev/null
done
jq -c '.samples|map(select(.prompt_tokens==512))|group_by(.engine)[]|
    def median: sort|if length==5 then .[2] else error("expected five samples") end;
    [.[0].engine,(map(.device.busy_ns)|median),(map(.device.idle_ns)|median),
        (map(.device.kernels)|median),(map(.device.h2d.bytes)|median),
        (map(.device.h2d.sum_ns)|median),(map(.device.kernel_sum_ns)|median)]' device/prefill.json
