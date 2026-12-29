#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in rank share single; do
    jq -ne --slurpfile old <(gzip -dc ../compact-residency/compact-five.jsonl.gz) \
        --slurpfile new <(gzip -dc "$arm"-five.jsonl.gz) '
        def keys: map([.round,.sample,.prompt,.result.ids,.result.token_logprobs]);
        ($old|length)==45 and ($old|keys)==($new|keys)'
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
      <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm"-five.jsonl.gz) |
      cmp - "$arm-five.json"
done
jq -ne --slurpfile a ../vector-projections/resume.json --slurpfile b single-resume.json '
    ($b[0].samples|length)==5 and $a[0].samples==$b[0].samples'
jq -ne --slurpfile a ../vector-projections/stream.json --slurpfile b single-stream-a4.json '
    def results: map([.input,.result.token_ids,.result.logits,.result.verified_positions]);
    ($b[0]|length)==7 and ($a[0]|results)==($b[0]|results)'
jq -e --arg worker "$(awk '/single-deploy/{print $1}' binaries.sha256)" \
   --slurpfile a ../compact-residency/questions.json \
   --slurpfile b ../compact-residency/holdout.json '
  .worker_sha256==$worker and .panels==[$a[0],$b[0]] and
  all(.panels[]; .unchanged==384 and .control==.candidate)
' accuracy.json
