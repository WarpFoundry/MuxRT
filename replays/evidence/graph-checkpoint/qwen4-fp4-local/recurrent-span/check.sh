#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in span5 base5 ahead5;do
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
jq -ne --slurpfile a <(gzip -dc span5.jsonl.gz) --slurpfile b <(gzip -dc traced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' kernels.tsv |
    cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' device.json)
jq -e --slurpfile ref ../full-dispatch/device.json '
    . as $a | map(.prompt_tokens)==[16,128,512] and all(range(3); . as $i |
    $ref[0][$i] as $old | $a[$i] as $new |
    $new.prompt_tokens==$old.prompt_tokens and $new.device.h2d.bytes==$old.device.h2d.bytes and
    ($old.device.kernels-$new.device.kernels)==210*($new.prompt_tokens/8))' device.json
test "$(jq -r .worker_sha256 resume.json)" = "$(awk '$2=="installed/package/worker"{print $1}' binaries.sha256)"
test "$(awk 'NR==1{print $1}' binaries.sha256)" = "$(awk 'NR==1{print $1}' ../full-dispatch/rebuilt.sha256)"
test "$(awk '/delta_span/{sum+=$2}END{print sum}' kernels.tsv)" = 1920
awk '{s+=$1} END{printf "%.0f\n",s}' gaps.tsv | cmp - <(jq -r '.[2].device.idle_ns' device.json)
jq -e --slurpfile ref ../full-dispatch/accuracy.json --arg digest "$(jq -r .worker_sha256 resume.json)" '
    .worker_sha256==$digest and del(.worker_sha256)==($ref[0]|del(.worker_sha256)) and
    (.panels|length)==2 and all(.panels[];.unchanged==384 and .control==.candidate) and
    all(range(2);. as $i | $ref[0].panels[$i].candidate.responses_sha256==$ref[0].diagnostics[$i].muxrt_sha256)
' accuracy.json
jq -ne --slurpfile a <(gzip -dc span5.jsonl.gz) --slurpfile b <(gzip -dc aheadtraced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
jq -e --slurpfile ref device.json '
    def work: map([.prompt_tokens,.device.kernels,.device.h2d.bytes,.device.d2h.bytes]);
    work==($ref[0]|work)' ahead-device.json
awk '{s+=$1} END{printf "%.0f\n",s}' ahead-gaps.tsv | cmp - <(jq -r '.[2].device.idle_ns' ahead-device.json)
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' ahead-kernels.tsv |
    cmp - <(jq -r '.[2].device|"\(.kernel_sum_ns) \(.kernels)"' ahead-device.json)
