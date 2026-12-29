#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in old5 new5 qa5 stable5;do
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm.jsonl.gz") |
        cmp - "$arm.json"
    jq -ne --slurpfile a <(gzip -dc ../lookup-tiles/repeat.jsonl.gz) \
           --slurpfile b <(gzip -dc "$arm.jsonl.gz") '
        def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        ($b|length)==45 and all($b[];(.result.ids|length)==16 and
            (.result.token_logprobs|length)==16 and (.result.trace|length)==16) and
        ($a|output)==($b|output)'
done
jq -e --slurpfile r ../lookup-tiles/resume.json '
    .scored and .samples==$r[0].samples and all(.samples[];.full==.resumed)
' resume.json
cmp experts.json ../a4-experts.json
test "$(jq -r .worker_sha256 resume.json)" = "$(awk '$2=="fan/mixed-moe/worker"{print $1}' binaries.sha256)"
jq -ne --slurpfile a <(gzip -dc new5.jsonl.gz) --slurpfile b <(gzip -dc traced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' kernels.tsv |
    cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' device.json)
jq -e --slurpfile ref ../lookup-tiles/after.json '
    . as $a | map(.prompt_tokens)==[16,128,512] and all(range(3); . as $i |
    $ref[0][$i] as $old | $a[$i] as $new |
    $new.prompt_tokens==$old.prompt_tokens and $new.device.h2d.bytes==$old.device.h2d.bytes and
    ($old.device.kernels-$new.device.kernels)==199*($new.prompt_tokens/8))' device.json
# The quality run and the qa5 timing replay used one installed worker.
jq -e --slurpfile ref ../lookup-tiles/accuracy.json \
      --arg worker "$(awk '$2=="new/package/worker"{print $1}' qa.sha256)" '
    .worker_sha256==$worker and
    del(.worker_sha256)==($ref[0]|del(.worker_sha256)) and (.panels|length)==2 and
    all(.panels[];.unchanged==384 and .control==.candidate)
' accuracy.json
stable=$(awk '$2=="fan/no-debug"{print $1}' qa.sha256)
test "$(grep -c "^$stable  .*/mixed-moe/worker$" rebuilt.sha256)" -eq 2
jq -e --slurpfile prev resume.json --arg digest "$stable" '
    .worker_sha256==$digest and .samples==$prev[0].samples
' stable-resume.json
