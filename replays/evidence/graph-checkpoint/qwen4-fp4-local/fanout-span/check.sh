#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for run in control{1,2} wide{1,2};do
    gzip -dc "$run.jsonl.gz" |jq -c 'del(.ms,.elapsed_ms)' |cmp - \
        <(gzip -dc ../expert-retention/base.jsonl.gz|jq -c 'del(.ms,.elapsed_ms)')
    gzip -dc "$run.jsonl.gz" |jq -es --slurpfile base \
        <(gzip -dc ../expert-retention/base.jsonl.gz) -f ../expert-retention/score.jq >/dev/null
done
gzip -dc {control,wide}{1,2}.jsonl.gz |jq -es -f paired.jq|cmp - paired.json
cmp full.sha ../expert-retention/base.sha
