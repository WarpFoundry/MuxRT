#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in old5 new5 batch5 oldRepeat ringRepeat;do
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
jq -es --slurpfile ref ../full-dispatch/stable-resume.json '
    all(.[];.scored and .samples==$ref[0].samples and all(.samples[];.full==.resumed))
' resume.json batch-resume.json
cmp experts.json ../a4-experts.json
test "$(awk 'NR==1{print $1}' binaries.sha256)" = "$(awk 'NR==1{print $1}' ../full-dispatch/rebuilt.sha256)"
test "$(jq -r .worker_sha256 resume.json)" = "$(awk '$2=="new/package/worker"{print $1}' binaries.sha256)"
test "$(jq -r .worker_sha256 batch-resume.json)" = "$(awk '$2=="batch/package/worker"{print $1}' binaries.sha256)"
