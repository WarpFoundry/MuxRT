#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gzip -dc control-speed.jsonl.gz fixed-speed.jsonl.gz |jq -es --slurpfile prompts \
    <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f speed.jq |cmp - speed.json
gzip -dc fixed-input.jsonl.gz |jq -es -f ../joint-prefill/picks.jq |
    jq -e --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile control ../grouped-strides/answers.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile mx ../mx-span/answers.json --slurpfile route ../routed-mma/answers.json \
        --slurpfile terminal <(gzip -dc ../vocabulary-rounding/terminal.json.gz) \
        -f ../joint-prefill/report.jq |jq '{count,reference_both,control:.scores.control,trial:.scores.joint}' |cmp - panel.json
jq -R 'split(" ")|map(tonumber)' activity.txt|jq -es -f activity.jq|cmp - activity.json
