#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in b4 qread; do
    jq -ne --slurpfile old <(gzip -dc ../batched-prefill/tile-five.jsonl.gz) \
        --slurpfile new <(gzip -dc "$arm"-five.jsonl.gz) '
        def keys: map([.round,.sample,.prompt,.result.ids,.result.token_logprobs]);
        ($old|length)==45 and ($old|keys)==($new|keys)'
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
      <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm"-five.jsonl.gz) |
      cmp - "$arm-five.json"
done
jq -ne --slurpfile old <(gzip -dc ../batched-prefill/instrumented.jsonl.gz) \
    --slurpfile new <(gzip -dc instrumented.jsonl.gz) '
    def outputs: map([.sample,.prompt,.result.ids,.result.token_logprobs]);
    ($old|length)==9 and ($old|outputs)==($new|outputs)'
