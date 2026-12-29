#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
    <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc five.jsonl.gz) |
    cmp - five.json
jq -ne --slurpfile old <(gzip -dc ../projection-groups/span-five.jsonl.gz) \
       --slurpfile new <(gzip -dc five.jsonl.gz) \
       --slurpfile before <(gzip -dc before.jsonl.gz) \
       --slurpfile after <(gzip -dc after.jsonl.gz) '
    def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
    ($new|length)==45 and all($new[];
        (.result.ids|length)==16 and (.result.token_logprobs|length)==16) and
    ($new|output)==($old|output) and ($before|output)==($new[:9]|output)
    and ($after|output)==($before|output)'
jq -e --slurpfile old ../scored-resume/Qwen4-scored.json '
    .scored and .samples==$old[0].samples and all(.samples[];.full==.resumed)
' resume.json
for arm in before after;do
    awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' "$arm.tsv" |
        cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' "$arm.json")
done
jq -e --slurpfile before before.json '
    def last_span: map(select(.prompt_tokens==512))[0].device;
    ($before[0]|last_span) as $a | last_span as $b |
    $a.h2d.bytes==$b.h2d.bytes and ($a.h2d.count-$b.h2d.count)==896 and $b.kernels<$a.kernels
' after.json
for run in control repeat;do
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$run.jsonl.gz") |
        cmp - "$run.json"
    jq -ne --slurpfile a <(gzip -dc five.jsonl.gz) --slurpfile b <(gzip -dc "$run.jsonl.gz") '
        def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        ($a|output)==($b|output)'
done
jq -e --slurpfile b ../projection-groups/accuracy.json --slurpfile r resume.json '
    .worker_sha256==$r[0].worker_sha256 and
    del(.worker_sha256)==($b[0]|del(.worker_sha256)) and (.panels|length)==2 and
    all(.panels[]; .unchanged==384 and .control==.candidate)
' accuracy.json
