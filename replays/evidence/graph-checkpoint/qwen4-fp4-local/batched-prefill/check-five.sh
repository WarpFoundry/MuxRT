#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (( !$# )); then set -- tile read multi; fi
for run in "$@"; do
    jq -ne --slurpfile a <(gzip -dc ../flare-local/muxrt.jsonl.gz) \
        --slurpfile b <(gzip -dc "$run-five.jsonl.gz") '
        def result: map([.round,.sample,.prompt,.result.ids,.result.token_logprobs]);
        ($a|length)==45 and ($a|result)==($b|result)'
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$run-five.jsonl.gz") |
        cmp - "$run-five.json"
done
